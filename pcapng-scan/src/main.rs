fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = match args.get(1) {
        Some(p) => p.clone(),
        None => {
            eprintln!("usage: pcapng-scan <file.pcapng | -> [--events]");
            std::process::exit(2);
        }
    };
    let show_events = args.iter().any(|a| a == "--events");

    let (reader, size): (Box<dyn std::io::Read>, u64) = if path == "-" {
        (Box::new(std::io::stdin()), 0)
    } else {
        let f = match std::fs::File::open(&path) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("cannot open {}: {}", path, e);
                std::process::exit(1);
            }
        };
        let size = f.metadata().map(|m| m.len()).unwrap_or(0);
        (Box::new(f), size)
    };
    let started = std::time::Instant::now();

    let scanner = pcapng_scan::Scanner::new(reader);
    let summary = match scanner.scan_all(|ev| {
        if show_events {
            println!(
                "@{} {} len={}{}{}",
                ev.offset,
                ev.type_name(),
                ev.total_len,
                ev.packet
                    .as_ref()
                    .map(|p| format!(
                        " pkt[iface={:?} dir={} cap={} off={}]",
                        p.iface.map(|i| (i.section_gen, i.index)),
                        p.direction.as_str(),
                        p.cap_len,
                        p.data_offset
                    ))
                    .unwrap_or_default(),
                ev.error
                    .as_ref()
                    .map(|e| format!(" ERROR: {}", e))
                    .unwrap_or_default(),
            );
        }
    }) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("scan failed: {}", e);
            std::process::exit(1);
        }
    };

    let elapsed = started.elapsed();
    let mbps = if elapsed.as_secs_f64() > 0.0 {
        size as f64 / 1e6 / elapsed.as_secs_f64()
    } else {
        0.0
    };
    println!("--- summary ---");
    println!("file size:        {} bytes", size);
    println!("blocks total:     {}", summary.blocks_total);
    println!("packets total:    {}", summary.packets_total);
    println!("empty packets:    {}", summary.empty_packets);
    println!("sections:         {}", summary.sections);
    println!("interfaces:       {}", summary.interfaces);
    println!("bad blocks:       {}", summary.bad_blocks);
    println!(
        "first bad offset: {}",
        summary
            .first_bad_offset
            .map(|o| o.to_string())
            .unwrap_or_else(|| "none".into())
    );
    println!("resync bytes:     {}", summary.resync_bytes);
    println!("elapsed:          {:.3}s ({:.0} MB/s)", elapsed.as_secs_f64(), mbps);
}
