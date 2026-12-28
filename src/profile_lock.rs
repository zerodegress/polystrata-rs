use std::fs::{File, OpenOptions};
use std::path::Path;

#[derive(Debug)]
pub struct ProfileLease {
    _file: File,
}

pub fn lock_profile(path: &Path) -> Result<ProfileLease, String> {
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options
        .open(path)
        .map_err(|err| format!("{}: {err}", path.display()))?;
    file.try_lock()
        .map_err(|err| format!("{}: {err}", path.display()))?;
    Ok(ProfileLease { _file: file })
}
