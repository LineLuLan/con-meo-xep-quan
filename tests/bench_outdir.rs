use hpfn::{
    io::read_instance,
    validate::{Mode, validate},
};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const INPUT: &str = r#"{"L":8,"W":4,"pieces":[{"id":"p","quantity":1,"radius":1}]}"#;
const HEADER: &str = "file,n_max,shelf_n,b_n,final_n,ms,ne_checker,strategy,attempts,best_ms,trace";

struct Fixture(PathBuf);

impl Fixture {
    fn new(name: &str) -> Self {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        let root = std::env::temp_dir().join(format!(
            "hpfn-bench-{name}-{}-{}",
            std::process::id(),
            nonce.as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("inputs")).unwrap();
        fs::write(root.join("inputs/one.json"), INPUT).unwrap();
        Self(root)
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_hpfn"))
            .current_dir(&self.0)
            .args(args)
            .args(["--deadline", "1", "--threads", "2", "--strategy", "b"])
            .output()
            .unwrap()
    }

    fn bench(&self, args: &[&str]) -> Output {
        let mut command = vec!["bench", "inputs", "--csv", "bench.csv"];
        command.extend_from_slice(args);
        self.run(&command)
    }

    fn rows(&self) -> Vec<String> {
        let csv = fs::read_to_string(self.0.join("bench.csv")).unwrap();
        let mut lines = csv.lines();
        assert_eq!(lines.next(), Some(HEADER));
        lines.map(str::to_owned).collect()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn assert_success(output: Output) {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn bench_writes_the_same_layout_as_solve() {
    let fixture = Fixture::new("write");
    for name in ["two", "three", "four", "five"] {
        fs::write(fixture.0.join(format!("inputs/{name}.json")), INPUT).unwrap();
    }
    let solve = fixture.run(&["solve", "inputs/one.json", "-o", "solve.json"]);
    let stdout = String::from_utf8_lossy(&solve.stdout);
    let (_, best_ms) = stdout.trim_end().rsplit_once(" best_ms=").unwrap();
    assert!(best_ms.parse::<u64>().is_ok());
    assert_success(solve);
    assert_success(fixture.bench(&["--out-dir", "out", "--step", "2", "--limit", "2"]));

    let expected = fs::read(fixture.0.join("solve.json")).unwrap();
    assert_eq!(fs::read(fixture.0.join("out/five.json")).unwrap(), expected);
    assert_eq!(fs::read(fixture.0.join("out/one.json")).unwrap(), expected);
    assert_eq!(fs::read_dir(fixture.0.join("out")).unwrap().count(), 2);
    let rows = fixture.rows();
    let names: Vec<_> = rows
        .iter()
        .map(|row| row.split(',').next().unwrap())
        .collect();
    assert_eq!(names, ["five.json", "one.json"]);
}

#[test]
fn resume_preserves_a_valid_layout_and_logs_its_count() {
    let fixture = Fixture::new("valid");
    fs::create_dir(fixture.0.join("out")).unwrap();
    let path = fixture.0.join("out/one.json");
    let text = r#"{ "placements": [{ "set_id": 42, "piece_id": "p", "center": [2, 2] }] }"#;
    fs::write(&path, text).unwrap();
    fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_modified(UNIX_EPOCH + Duration::from_secs(1_000_000_000))
        .unwrap();
    let modified = fs::metadata(&path).unwrap().modified().unwrap();

    assert_success(fixture.bench(&["--out-dir", "out", "--resume"]));

    let n_max = read_instance(fixture.0.join("inputs/one.json"))
        .unwrap()
        .n_max();
    assert!(n_max > 0);
    assert_eq!(
        fixture.rows(),
        [format!("one.json,{n_max},0,0,1,0,0,resumed,0,0,resumed")]
    );
    assert_eq!(fs::read_to_string(&path).unwrap(), text);
    assert_eq!(fs::metadata(&path).unwrap().modified().unwrap(), modified);
}

#[test]
fn resume_replaces_corrupt_and_checker_only_layouts() {
    let fixture = Fixture::new("replace");
    let second = fixture.0.join("inputs/two.json");
    fs::write(&second, INPUT).unwrap();
    let inst = read_instance(second).unwrap();
    fs::create_dir(fixture.0.join("out")).unwrap();
    fs::write(fixture.0.join("out/one.json"), "{").unwrap();
    let checker_only = r#"{"placements":[
        {"set_id":1,"piece_id":"p","center":[2,2]},
        {"set_id":2,"piece_id":"p","center":[5,2]}]}"#;
    fs::write(fixture.0.join("out/two.json"), checker_only).unwrap();
    assert_eq!(validate(&inst, checker_only, Mode::Checker).unwrap().ne, 0);
    assert_eq!(validate(&inst, checker_only, Mode::Strict).unwrap().ne, 2);

    assert_success(fixture.bench(&["--out-dir", "out", "--resume", "--step", "1"]));

    for name in ["one", "two"] {
        let text = fs::read_to_string(fixture.0.join(format!("out/{name}.json"))).unwrap();
        let strict = validate(&inst, &text, Mode::Strict).unwrap();
        assert_eq!(strict.ne, 0);
        assert!(strict.n_valid > 0);
    }
    let rows = fixture.rows();
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(|row| row.split(',').nth(7) == Some("b")));
}

#[test]
fn resume_requires_an_output_directory() {
    let fixture = Fixture::new("requires");
    let output = fixture.bench(&["--resume"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("--out-dir"));
    assert!(!fixture.0.join("bench.csv").exists());
}

#[test]
fn bench_without_an_output_directory_still_logs_the_solve() {
    let fixture = Fixture::new("legacy");
    let inst = read_instance(fixture.0.join("inputs/one.json")).unwrap();
    assert_success(fixture.bench(&[]));

    let rows = fixture.rows();
    assert_eq!(rows.len(), 1);
    let fields: Vec<_> = rows[0].split(',').collect();
    assert_eq!(fields.len(), 11);
    assert_eq!(fields[0], "one.json");
    assert_eq!(fields[1].parse::<usize>().unwrap(), inst.n_max());
    // Short positive deadlines now leave time for search, so it may beat the shelf.
    assert!(fields[2].parse::<usize>().unwrap() <= fields[4].parse::<usize>().unwrap());
    assert!(fields[4].parse::<usize>().unwrap() > 0);
    assert_eq!(&fields[6..9], ["0", "b", "0"]);
    assert!(fields[9].parse::<u64>().unwrap() <= fields[5].parse::<u64>().unwrap());
    assert!(fields[10].starts_with(&format!("shelf:{}@", fields[2])));
    assert!(fields[10].contains(&format!(";cells_end:{}@", fields[4])));
    assert!(fields[10].contains(&format!(":{}@{};", fields[4], fields[9])));
    assert!(!fields[10].contains("race_end"));
    assert_eq!(fs::read_dir(&fixture.0).unwrap().count(), 2);
}
