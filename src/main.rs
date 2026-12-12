use attributable_audit::cli::run;

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    std::process::exit(run(argv));
}
