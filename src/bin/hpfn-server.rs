//! Jobs publish a complete result only after checking the exact download bytes.
//! The solver owns cancellation. Keep measuring its I/O reserve under contention.
use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, FromRequest, Path, Query, Request, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use clap::Parser;
use hpfn::{
    io::{emit, parse_instance},
    solve::{Options, Progress, QUICK_DEADLINE, SLOW_DEADLINE, solve_from},
    validate::{Mode, Report, validate},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    env, fs,
    net::SocketAddr,
    path::{Path as FsPath, PathBuf},
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};
use tokio::{net::TcpListener, task, time};
use tower_http::services::ServeDir;

#[derive(Parser)]
struct Cli {
    #[arg(long, default_value = "127.0.0.1:8080")]
    bind: SocketAddr,
    #[arg(long, default_value = "data/train")]
    data: PathBuf,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum JobMode {
    #[default]
    Contest,
    Quick,
    Slow,
    Custom,
}

#[derive(Debug, Default, Deserialize)]
struct JobQuery {
    #[serde(default)]
    mode: JobMode,
    seconds: Option<String>,
}

fn options_for(mode: JobMode, seconds: Option<&str>) -> Result<Options, String> {
    match mode {
        JobMode::Quick => Options::timed(QUICK_DEADLINE),
        JobMode::Slow => Options::timed(SLOW_DEADLINE),
        JobMode::Custom => {
            let secs = seconds
                .ok_or("custom mode requires seconds")?
                .parse()
                .map_err(|_| "seconds must be a number")?;
            Options::timed(secs)
        }
        JobMode::Contest => {
            let mut opts = Options::contest();
            if let Some(value) = seconds {
                opts.deadline = value.parse().map_err(|_| "invalid HPFN_DEADLINE_SECS")?;
            }
            Ok(opts)
        }
    }
}

struct Output {
    text: Bytes,
    report: Value,
}

struct Finished {
    elapsed_ms: u128,
    result: Result<Output, String>,
}

struct Job {
    mode: JobMode,
    budget_ms: Option<u128>,
    start: Instant,
    progress: Arc<Mutex<Progress>>,
    n_max: OnceLock<usize>,
    finished: OnceLock<Finished>,
}

type Jobs = Arc<Mutex<HashMap<String, Arc<Job>>>>;

fn metrics(r: &Report) -> Value {
    json!({"Nf": r.n_valid, "Ne": r.ne, "WA": r.wa, "min_gap": r.min_gap})
}

impl Job {
    fn run(
        &self,
        id: &str,
        input: String,
        opts: Result<Options, String>,
        threads: usize,
    ) -> Result<Output, String> {
        let inst = parse_instance(&input)?;
        self.n_max.set(inst.n_max()).unwrap();
        let opts = Options {
            threads,
            progress: Some(self.progress.clone()),
            ..opts?
        };
        let outcome = solve_from(&inst, &opts, self.start)?;
        let text = emit(&inst, &outcome.solution);
        let strict = validate(&inst, &text, Mode::Strict)?;
        let checker = validate(&inst, &text, Mode::Checker)?;
        if env::var("HPFN_KEEP").as_deref() == Ok("1") {
            let dir = std::path::Path::new("results/server").join(id);
            fs::create_dir_all(&dir)
                .and_then(|_| fs::write(dir.join("input.json"), input))
                .and_then(|_| fs::write(dir.join("placements.json"), &text))
                .map_err(|e| format!("HPFN_KEEP: {e}"))?;
        }
        Ok(Output {
            text: text.into(),
            report: json!({"strict": metrics(&strict), "checker": metrics(&checker)}),
        })
    }

    fn output(&self) -> Result<&Output, StatusCode> {
        self.finished
            .get()
            .and_then(|f| f.result.as_ref().ok())
            .ok_or(StatusCode::CONFLICT)
    }
}

fn thread_budget(running: usize) -> usize {
    (Options::default().threads / (running + 1)).max(2)
}

async fn submit(
    State(jobs): State<Jobs>,
    Query(query): Query<JobQuery>,
    request: Request,
) -> Result<Json<Value>, Response> {
    let start = Instant::now();
    if query.seconds.is_some() && !matches!(query.mode, JobMode::Custom) {
        return Err((StatusCode::BAD_REQUEST, "seconds requires mode=custom").into_response());
    }
    // A malformed contest override remains a job failure. Client errors
    // must return before reading the upload or reserving a slot.
    let opts = match query.mode {
        JobMode::Contest => options_for(query.mode, env::var("HPFN_DEADLINE_SECS").ok().as_deref()),
        _ => Ok(options_for(query.mode, query.seconds.as_deref())
            .map_err(|message| (StatusCode::BAD_REQUEST, message).into_response())?),
    };
    let budget_ms = opts
        .as_ref()
        .ok()
        .and_then(|o| Duration::try_from_secs_f64(o.deadline).ok())
        .map(|d| d.as_millis());
    // Read raw text so curl --data-binary works with its default content type.
    let input = String::from_request(request, &())
        .await
        .map_err(IntoResponse::into_response)?;
    let id = format!("{:032x}", rand::random::<u128>());
    let job = Arc::new(Job {
        mode: query.mode,
        budget_ms,
        start,
        progress: Arc::new(Mutex::new(Progress {
            phase: "parse",
            best_n: 0,
        })),
        n_max: OnceLock::new(),
        finished: OnceLock::new(),
    });
    // Take the count and reserve a slot in a single critical section.
    let threads = {
        let mut jobs = jobs.lock().unwrap();
        let running = jobs.values().filter(|j| j.finished.get().is_none()).count();
        jobs.insert(id.clone(), job.clone());
        thread_budget(running)
    };
    let response = Json(json!({"id": id}));
    tokio::spawn(async move {
        let worker = job.clone();
        let key = id.clone();
        let result = task::spawn_blocking(move || worker.run(&key, input, opts, threads))
            .await
            .unwrap_or_else(|_| Err("solver thread failed".into()));
        job.finished.get_or_init(|| Finished {
            elapsed_ms: start.elapsed().as_millis(),
            result,
        });
        time::sleep(Duration::from_secs(3600)).await;
        jobs.lock().unwrap().remove(&id);
    });
    Ok(response)
}

fn find(jobs: &Jobs, id: &str) -> Result<Arc<Job>, StatusCode> {
    jobs.lock()
        .unwrap()
        .get(id)
        .cloned()
        .ok_or(StatusCode::NOT_FOUND)
}

async fn status(
    State(jobs): State<Jobs>,
    Path(id): Path<String>,
) -> Result<Json<Value>, StatusCode> {
    let job = find(&jobs, &id)?;
    let finished = job.finished.get();
    let progress = job.progress.lock().unwrap();
    let error = finished.and_then(|f| f.result.as_ref().err());
    let state = match (finished, error) {
        (None, _) => "running",
        (_, Some(_)) => "failed",
        _ => "done",
    };
    Ok(Json(json!({
        "state": state,
        "mode": job.mode,
        "budget_ms": job.budget_ms,
        "elapsed_ms": finished.map_or_else(|| job.start.elapsed().as_millis(), |f| f.elapsed_ms),
        "best_n": progress.best_n,
        "n_max": job.n_max.get().copied().unwrap_or_default(),
        "phase": if finished.is_some() { state } else { progress.phase },
        "error": error,
    })))
}

async fn result(
    State(jobs): State<Jobs>,
    Path(id): Path<String>,
) -> Result<impl IntoResponse, StatusCode> {
    let job = find(&jobs, &id)?;
    Ok((
        [
            (header::CONTENT_TYPE, "application/json"),
            (
                header::CONTENT_DISPOSITION,
                "attachment; filename=placements.json",
            ),
        ],
        job.output()?.text.clone(),
    ))
}

async fn report(
    State(jobs): State<Jobs>,
    Path(id): Path<String>,
) -> Result<Json<Value>, StatusCode> {
    let job = find(&jobs, &id)?;
    Ok(Json(job.output()?.report.clone()))
}

fn valid_name(name: &str) -> bool {
    name.strip_prefix("set_")
        .and_then(|s| s.strip_suffix(".json"))
        .is_some_and(|s| s.len() == 6 && s.bytes().all(|b| b.is_ascii_digit()))
}

fn dataset_names(dir: &FsPath) -> std::io::Result<Vec<String>> {
    let entries = match fs::read_dir(dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        other => other?,
    };
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry?;
        if let Ok(name) = entry.file_name().into_string()
            && valid_name(&name)
            && entry.file_type()?.is_file()
        {
            files.push(name);
        }
    }
    files.sort_unstable();
    Ok(files)
}

fn dataset_bytes(dir: &FsPath, name: &str) -> Result<Vec<u8>, StatusCode> {
    if !valid_name(name) {
        return Err(StatusCode::BAD_REQUEST);
    }
    let path = dir.join(name);
    if !fs::symlink_metadata(&path).is_ok_and(|meta| meta.is_file()) {
        return Err(StatusCode::NOT_FOUND);
    }
    fs::read(path).map_err(|_| StatusCode::NOT_FOUND)
}

async fn dataset(State(dir): State<PathBuf>) -> Result<Json<Value>, StatusCode> {
    let files = task::spawn_blocking(move || dataset_names(&dir))
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    Ok(Json(json!({"files": files})))
}

async fn dataset_file(
    State(dir): State<PathBuf>,
    Path(name): Path<String>,
) -> Result<impl IntoResponse, StatusCode> {
    let bytes = task::spawn_blocking(move || dataset_bytes(&dir, &name))
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)??;
    Ok(([(header::CONTENT_TYPE, "application/json")], bytes))
}

#[tokio::main]
async fn main() -> std::io::Result<()> {
    let cli = Cli::parse();
    let listener = TcpListener::bind(cli.bind).await?;
    let app = Router::new()
        .route("/dataset", get(dataset))
        .route("/dataset/{name}", get(dataset_file))
        .with_state(cli.data)
        .route("/healthz", get(|| async { "ok" }))
        .route("/jobs", post(submit))
        .route("/jobs/{id}", get(status))
        .route("/jobs/{id}/result", get(result))
        .route("/jobs/{id}/report", get(report))
        .layer(DefaultBodyLimit::max(5 * 1024 * 1024))
        .fallback_service(ServeDir::new("web"))
        .with_state(Jobs::default());
    println!("http://{}", listener.local_addr()?);
    axum::serve(listener, app).await
}

#[test]
fn simultaneous_jobs_share_the_starting_budget() {
    let threads = Options::default().threads;
    assert_eq!(
        [0, 1, 2, 3, 8].map(thread_budget),
        [1, 2, 3, 4, 9].map(|jobs| (threads / jobs).max(2))
    );
}

#[cfg(test)]
#[tokio::test(start_paused = true)]
async fn finished_job_expires_even_without_further_requests() {
    let jobs = Jobs::default();
    let request = Request::new(axum::body::Body::from("{}"));
    let Json(response) = submit(State(jobs.clone()), Query(JobQuery::default()), request)
        .await
        .unwrap();
    let id = response["id"].as_str().unwrap();
    let job = find(&jobs, id).unwrap();
    while job.finished.get().is_none() {
        task::yield_now().await;
    }
    assert!(job.output().is_err());
    time::advance(Duration::from_secs(3599)).await;
    assert!(find(&jobs, id).is_ok());
    time::sleep(Duration::from_secs(2)).await;
    assert!(jobs.lock().unwrap().is_empty());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_preset() {
        let opts = options_for(JobMode::Quick, None).unwrap();
        assert_eq!(opts.deadline, 45.);
        assert_eq!(opts.cell_budget, Some(15.));
        assert_eq!(opts.double, 1);
        assert_eq!(opts.double_secs, 5.);
        assert_eq!(opts.squeeze_secs, 10.);
    }

    #[test]
    fn default_remains_contest() {
        let opts = options_for(JobQuery::default().mode, None).unwrap();
        let contest = Options::contest();
        assert_eq!(opts.deadline, contest.deadline);
        assert_eq!(opts.cell_budget, contest.cell_budget);
        assert_eq!(opts.double, contest.double);
        assert_eq!(opts.double_secs, contest.double_secs);
        assert_eq!(opts.squeeze_secs, contest.squeeze_secs);
    }

    #[test]
    fn quick_ignores_deadline_override() {
        assert_eq!(
            options_for(JobMode::Quick, Some("7")).unwrap().deadline,
            45.
        );
    }

    #[test]
    fn quick_ignores_malformed_override() {
        assert_eq!(
            options_for(JobMode::Quick, Some("bad")).unwrap().deadline,
            45.
        );
    }

    #[test]
    fn contest_uses_override() {
        for secs in ["7", "290"] {
            let actual = options_for(JobMode::Contest, Some(secs)).unwrap();
            let mut expected = Options::contest();
            expected.deadline = secs.parse().unwrap();
            assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
        }
        let slow = options_for(JobMode::Slow, Some("7")).unwrap();
        assert_eq!(slow.deadline, SLOW_DEADLINE);
        assert_eq!((slow.tile_keep, slow.squeeze_starts), (3, 4));
    }

    #[test]
    fn contest_rejects_malformed_override() {
        assert!(options_for(JobMode::Contest, Some("bad")).is_err());
    }

    #[test]
    fn bad_mode_is_a_client_error() {
        let uri = "/jobs?mode=other".parse().unwrap();
        let error = Query::<JobQuery>::try_from_uri(&uri).unwrap_err();
        assert_eq!(error.into_response().status(), StatusCode::BAD_REQUEST);
    }

    fn temp_path() -> PathBuf {
        env::temp_dir().join(format!("hpfn-{:032x}", rand::random::<u128>()))
    }

    #[test]
    fn dataset_sorts_regular_matching_files() {
        let dir = temp_path();
        fs::create_dir(&dir).unwrap();
        for file in [
            "set_000002.json",
            "set_000001.json",
            "notes.txt",
            "set_1.json",
        ] {
            fs::write(dir.join(file), "").unwrap();
        }
        fs::create_dir(dir.join("set_000003.json")).unwrap();
        let names = dataset_names(&dir).unwrap();
        fs::remove_dir_all(dir).unwrap();
        assert_eq!(names, ["set_000001.json", "set_000002.json"]);
    }

    #[test]
    fn missing_dataset_is_empty() {
        assert!(dataset_names(&temp_path()).unwrap().is_empty());
    }

    #[test]
    fn invalid_dataset_paths_are_rejected() {
        for name in ["../Cargo.toml", "..", "set_000001.txt", "a/b", "a\\b"] {
            assert_eq!(
                dataset_bytes(&temp_path(), name),
                Err(StatusCode::BAD_REQUEST)
            );
        }
    }

    #[test]
    fn missing_dataset_file_is_not_found() {
        assert_eq!(
            dataset_bytes(&temp_path(), "set_000001.json"),
            Err(StatusCode::NOT_FOUND)
        );
    }

    #[test]
    fn dataset_directory_is_not_a_file() {
        let dir = temp_path();
        fs::create_dir_all(dir.join("set_000001.json")).unwrap();
        let result = dataset_bytes(&dir, "set_000001.json");
        fs::remove_dir_all(dir).unwrap();
        assert_eq!(result, Err(StatusCode::NOT_FOUND));
    }

    #[test]
    fn dataset_preserves_bytes() {
        let dir = temp_path();
        fs::create_dir(&dir).unwrap();
        let name = "set_000001.json";
        fs::write(dir.join(name), b"{}\r\n").unwrap();
        let bytes = dataset_bytes(&dir, name).unwrap();
        fs::remove_dir_all(dir).unwrap();
        assert_eq!(bytes, b"{}\r\n");
    }
}
