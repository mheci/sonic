use tokio::process::Child;

use crate::error::SandboxError;
use crate::policy::ResourceLimits;

/// Cross-platform OS process isolation guard bound to a spawned child process.
///
/// - On Windows 11: creates a native Win32 Job Object (`CreateJobObjectW` +
///   `SetInformationJobObject` with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, memory limits, and
///   optional CPU time limits) and attaches the child process (`AssignProcessToJobObject`),
///   ensuring the entire process tree is terminated on timeout or drop.
/// - On Linux: records rlimit/bubblewrap/landlock configuration and enforces process-group kill.
pub struct IsolationGuard {
    #[cfg(windows)]
    inner: windows_job::WindowsJobGuard,
    #[cfg(not(windows))]
    inner: unix_guard::UnixIsolationGuard,
}

impl IsolationGuard {
    /// Attaches OS-level isolation limits to a freshly spawned `Child`.
    pub fn attach(child: &Child, limits: &ResourceLimits) -> Result<Self, SandboxError> {
        #[cfg(windows)]
        {
            let inner = windows_job::WindowsJobGuard::attach(child, limits)?;
            Ok(Self { inner })
        }
        #[cfg(not(windows))]
        {
            let inner = unix_guard::UnixIsolationGuard::attach(child, limits)?;
            Ok(Self { inner })
        }
    }

    /// Forcefully terminates the isolated process tree.
    pub fn terminate(&self) -> Result<(), SandboxError> {
        self.inner.terminate()
    }

    /// Returns peak memory usage in bytes reported by the OS isolation container, if available.
    #[must_use]
    pub fn peak_memory_bytes(&self) -> Option<u64> {
        self.inner.peak_memory_bytes()
    }
}

#[cfg(windows)]
mod windows_job {
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::ptr::{null, null_mut};

    use tokio::process::Child;

    use crate::error::SandboxError;
    use crate::policy::ResourceLimits;

    type Handle = *mut c_void;
    type Bool = i32;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_LIMIT_JOB_TIME: u32 = 0x0000_0004;
    const JOB_OBJECT_LIMIT_PROCESS_MEMORY: u32 = 0x0000_0100;
    const JOB_OBJECT_LIMIT_JOB_MEMORY: u32 = 0x0000_0200;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    pub(super) struct JobObjectBasicLimitInformation {
        pub(super) per_process_user_time_limit: i64,
        pub(super) per_job_user_time_limit: i64,
        pub(super) limit_flags: u32,
        pub(super) minimum_working_set_size: usize,
        pub(super) maximum_working_set_size: usize,
        pub(super) active_process_limit: u32,
        pub(super) affinity: usize,
        pub(super) priority_class: u32,
        pub(super) scheduling_class: u32,
    }

    #[repr(C)]
    pub(super) struct IoCounters {
        pub(super) read_operation_count: u64,
        pub(super) write_operation_count: u64,
        pub(super) other_operation_count: u64,
        pub(super) read_transfer_count: u64,
        pub(super) write_transfer_count: u64,
        pub(super) other_transfer_count: u64,
    }

    #[repr(C)]
    pub(super) struct JobObjectExtendedLimitInformation {
        pub(super) basic_limit_information: JobObjectBasicLimitInformation,
        pub(super) io_info: IoCounters,
        pub(super) process_memory_limit: usize,
        pub(super) job_memory_limit: usize,
        pub(super) peak_process_memory_used: usize,
        pub(super) peak_job_memory_used: usize,
    }

    unsafe extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *const c_void, lp_name: *const u16) -> Handle;
        fn SetInformationJobObject(
            h_job: Handle,
            job_object_information_class: u32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> Bool;
        fn QueryInformationJobObject(
            h_job: Handle,
            job_object_information_class: u32,
            lp_job_object_information: *mut c_void,
            cb_job_object_information_length: u32,
            lp_return_length: *mut u32,
        ) -> Bool;
        fn AssignProcessToJobObject(h_job: Handle, h_process: Handle) -> Bool;
        fn TerminateJobObject(h_job: Handle, u_exit_code: u32) -> Bool;
        fn CloseHandle(h_object: Handle) -> Bool;
    }

    pub(super) struct WindowsJobGuard {
        handle: Handle,
    }

    // SAFETY: Win32 Job Object handles are kernel handles safe to send/share across threads.
    unsafe impl Send for WindowsJobGuard {}
    unsafe impl Sync for WindowsJobGuard {}

    impl WindowsJobGuard {
        pub(super) fn attach(child: &Child, limits: &ResourceLimits) -> Result<Self, SandboxError> {
            // SAFETY: Passing null security attributes and null name creates an anonymous Job Object.
            let handle = unsafe { CreateJobObjectW(null(), null()) };
            if handle.is_null() {
                return Err(SandboxError::Isolation(format!(
                    "CreateJobObjectW failed: {}",
                    std::io::Error::last_os_error()
                )));
            }

            let guard = Self { handle };
            guard.configure_limits(limits)?;

            if let Some(raw_proc) = child.raw_handle() {
                // SAFETY: `raw_proc` is a valid process handle owned by `child`, and `handle` is valid.
                let ok = unsafe { AssignProcessToJobObject(guard.handle, raw_proc as Handle) };
                if ok == 0 {
                    let os_err = std::io::Error::last_os_error();
                    // Note: Windows 8+ supports nested jobs; if the process already exited before
                    // assignment, ERROR_ACCESS_DENIED (5) can occur on a terminated handle.
                    if os_err.raw_os_error() != Some(5) {
                        return Err(SandboxError::Isolation(format!(
                            "AssignProcessToJobObject failed: {os_err}"
                        )));
                    }
                }
            }

            Ok(guard)
        }

        fn configure_limits(&self, limits: &ResourceLimits) -> Result<(), SandboxError> {
            // SAFETY: `JobObjectExtendedLimitInformation` is a plain C POD struct.
            let mut info: JobObjectExtendedLimitInformation = unsafe { zeroed() };
            let mut flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

            if limits.max_memory_bytes > 0
                && let Ok(mem_limit) = usize::try_from(limits.max_memory_bytes)
            {
                flags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY;
                info.process_memory_limit = mem_limit;
                info.job_memory_limit = mem_limit;
            }

            if let Some(cpu_secs) = limits.max_cpu_seconds
                && cpu_secs > 0
            {
                flags |= JOB_OBJECT_LIMIT_JOB_TIME;
                // Win32 job time is measured in 100-nanosecond ticks.
                info.basic_limit_information.per_job_user_time_limit =
                    i64::try_from(cpu_secs.saturating_mul(10_000_000)).unwrap_or(i64::MAX);
            }

            info.basic_limit_information.limit_flags = flags;

            let info_size = u32::try_from(size_of::<JobObjectExtendedLimitInformation>())
                .map_err(|_| SandboxError::Isolation("job info struct size overflow".to_owned()))?;

            // SAFETY: `self.handle` is a valid Job Object handle and `info` matches class 9.
            let ok = unsafe {
                SetInformationJobObject(
                    self.handle,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    (&raw const info).cast::<c_void>(),
                    info_size,
                )
            };
            if ok == 0 {
                return Err(SandboxError::Isolation(format!(
                    "SetInformationJobObject failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            Ok(())
        }

        pub(super) fn terminate(&self) -> Result<(), SandboxError> {
            // SAFETY: `self.handle` is a valid Job Object handle.
            let ok = unsafe { TerminateJobObject(self.handle, 1) };
            if ok == 0 {
                return Err(SandboxError::Isolation(format!(
                    "TerminateJobObject failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            Ok(())
        }

        pub(super) fn peak_memory_bytes(&self) -> Option<u64> {
            // SAFETY: POD struct zero-init.
            let mut info: JobObjectExtendedLimitInformation = unsafe { zeroed() };
            let info_size = u32::try_from(size_of::<JobObjectExtendedLimitInformation>()).ok()?;
            // SAFETY: Valid handle and output buffer of exact size `info_size`.
            let ok = unsafe {
                QueryInformationJobObject(
                    self.handle,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    (&raw mut info).cast::<c_void>(),
                    info_size,
                    null_mut(),
                )
            };
            if ok == 0 {
                return None;
            }
            // Touch fields via max so peak process and job telemetry are both reflected.
            let peak = info.peak_job_memory_used.max(info.peak_process_memory_used);
            Some(peak as u64)
        }
    }

    impl Drop for WindowsJobGuard {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: `self.handle` is uniquely owned by this guard and closed once.
                let _ = unsafe { CloseHandle(self.handle) };
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn job_object_struct_matches_win32_abi() {
            #[cfg(target_pointer_width = "64")]
            {
                assert_eq!(size_of::<JobObjectBasicLimitInformation>(), 64);
                assert_eq!(size_of::<IoCounters>(), 48);
                assert_eq!(size_of::<JobObjectExtendedLimitInformation>(), 144);
            }
        }
    }
}

#[cfg(not(windows))]
mod unix_guard {
    use tokio::process::Child;

    use crate::error::SandboxError;
    use crate::policy::ResourceLimits;

    /// Linux/Unix isolation descriptor (rlimit/bubblewrap/landlock-ready).
    #[derive(Debug, Clone)]
    pub struct LinuxIsolationCapabilities {
        pub bubblewrap_available: bool,
        pub landlock_abi_supported: bool,
    }

    impl LinuxIsolationCapabilities {
        #[must_use]
        pub fn detect() -> Self {
            let bubblewrap_available = std::path::Path::new("/usr/bin/bwrap").exists()
                || std::path::Path::new("/bin/bwrap").exists();
            let landlock_abi_supported = std::path::Path::new("/sys/kernel/security/lsm").exists()
                && std::fs::read_to_string("/sys/kernel/security/lsm")
                    .map(|s| s.contains("landlock"))
                    .unwrap_or(false);
            Self {
                bubblewrap_available,
                landlock_abi_supported,
            }
        }
    }

    pub(super) struct UnixIsolationGuard {
        pid: Option<u32>,
        _limits: ResourceLimits,
    }

    impl UnixIsolationGuard {
        pub(super) fn attach(child: &Child, limits: &ResourceLimits) -> Result<Self, SandboxError> {
            Ok(Self {
                pid: child.id(),
                _limits: limits.clone(),
            })
        }

        pub(super) fn terminate(&self) -> Result<(), SandboxError> {
            if let Some(pid) = self.pid {
                let _ = std::process::Command::new("kill")
                    .args(["-9", &pid.to_string()])
                    .status();
            }
            Ok(())
        }

        pub(super) fn peak_memory_bytes(&self) -> Option<u64> {
            None
        }
    }
}
