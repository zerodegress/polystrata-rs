fn main() {
    println!("cargo:rerun-if-changed=internal/backend/backend.proto");
    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .compile_protos(&["internal/backend/backend.proto"], &["internal/backend"])
        .expect("compile backend proto");
}
