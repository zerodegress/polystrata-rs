use std::fs::File;
use std::path::Path;

#[derive(Debug)]
pub struct ProfileLease {
    _file: File,
}

pub fn lock_profile(_path: &Path) -> Result<ProfileLease, String> {
    Err("not implemented".to_string())
}
