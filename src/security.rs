use anyhow::{Context, Result, bail};

/// Run the model engine only under the unprivileged master account.
pub fn enforce_master_runtime_identity() -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        let mut real_uid = 0;
        let mut effective_uid = 0;
        let mut saved_uid = 0;
        let mut real_gid = 0;
        let mut effective_gid = 0;
        let mut saved_gid = 0;
        let uid_status =
            unsafe { libc::getresuid(&mut real_uid, &mut effective_uid, &mut saved_uid) };
        let gid_status =
            unsafe { libc::getresgid(&mut real_gid, &mut effective_gid, &mut saved_gid) };
        if uid_status != 0 || gid_status != 0 {
            return Err(std::io::Error::last_os_error())
                .context("Could not verify the engine process identity");
        }
        if [real_uid, effective_uid, saved_uid] != [1000, 1000, 1000]
            || [real_gid, effective_gid, saved_gid] != [1000, 1000, 1000]
        {
            bail!(
                "AIEcosystem must run only as master (UID:GID 1000:1000); current IDs are UID {:?}, GID {:?}",
                [real_uid, effective_uid, saved_uid],
                [real_gid, effective_gid, saved_gid]
            );
        }
        if unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) } != 0 {
            return Err(std::io::Error::last_os_error())
                .context("Could not enable no_new_privs for the engine");
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        if unsafe { libc::geteuid() } != 1000 || unsafe { libc::getegid() } != 1000 {
            bail!("AIEcosystem must run as master (UID:GID 1000:1000)");
        }
    }
    Ok(())
}
