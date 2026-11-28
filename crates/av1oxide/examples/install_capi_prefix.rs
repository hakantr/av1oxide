//! Resmî drop-in `libdav1d` (`1.5.4` / API `7.0.0`) C-ABI sistem öneki (`prefix/`) kurucusu.
//!
//! Kullanım:
//!   cargo run --locked --release -p av1oxide --example install_capi_prefix -- <prefix> [--target-dir <dir>]
//!
//! Hedef `<prefix>` dizinine aşağıdakileri işlemsel (ön-doğrulama + sahneleme + atomik `rename` +
//! hata anında tam geri alma) olarak kurar:
//! - `include/dav1d/{common,data,dav1d,headers,picture,version}.h` (6 resmî C başlığı)
//! - Linux: `lib/libdav1d.so.7.0.0`, `lib/libdav1d.so.7` -> `libdav1d.so.7.0.0`,
//!   `lib/libdav1d.so` -> `libdav1d.so.7` (`DT_SONAME = libdav1d.so.7`) ve `lib/libdav1d.a`
//! - macOS: `lib/libdav1d.7.dylib`, `lib/libdav1d.dylib` -> `libdav1d.7.dylib`
//!   (`install_name = @rpath/libdav1d.7.dylib`) ve `lib/libdav1d.a`
//! - `lib/pkgconfig/dav1d.pc` (`Version: 1.5.4`)

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

const DAV1D_PC_VERSION: &str = "1.5.4";
const DAV1D_API_VERSION: &str = "7.0.0";
const DAV1D_SOVER: &str = "7";
const HEADER_NAMES: [&str; 6] = [
    "common.h",
    "data.h",
    "dav1d.h",
    "headers.h",
    "picture.h",
    "version.h",
];
const DAV1D_CAPI_SYMBOLS: [&str; 19] = [
    "dav1d_apply_grain",
    "dav1d_close",
    "dav1d_data_create",
    "dav1d_data_props_unref",
    "dav1d_data_unref",
    "dav1d_data_wrap",
    "dav1d_data_wrap_user_data",
    "dav1d_default_settings",
    "dav1d_flush",
    "dav1d_get_decode_error_data_props",
    "dav1d_get_event_flags",
    "dav1d_get_frame_delay",
    "dav1d_get_picture",
    "dav1d_open",
    "dav1d_parse_sequence_header",
    "dav1d_picture_unref",
    "dav1d_send_data",
    "dav1d_version",
    "dav1d_version_api",
];

fn dav1d_def_contents() -> String {
    let mut out = String::from("LIBRARY dav1d.dll\nEXPORTS\n");
    for sym in DAV1D_CAPI_SYMBOLS {
        out.push_str("    ");
        out.push_str(sym);
        out.push('\n');
    }
    out
}

fn windows_msvc_machine(target_triple: Option<&str>) -> &'static str {
    let t = target_triple.unwrap_or(env::consts::ARCH);
    if t.contains("arm64ec") {
        "ARM64EC"
    } else if t.contains("aarch64") || t.contains("arm64") {
        "ARM64"
    } else if t.contains("i686") || t.contains("i586") || t == "x86" {
        "X86"
    } else {
        "X64"
    }
}

fn windows_gnu_machine(target_triple: Option<&str>) -> &'static str {
    let t = target_triple.unwrap_or(env::consts::ARCH);
    if t.contains("aarch64") || t.contains("arm64") {
        "arm64"
    } else if t.contains("i686") || t.contains("i586") || t == "x86" {
        "i386"
    } else {
        "i386:x86-64"
    }
}

fn try_generate_windows_import_lib(
    platform: TargetPlatform,
    target_triple: Option<&str>,
    rel_dir: &Path,
) -> Option<PathBuf> {
    let def_path = rel_dir.join("dav1d_exports.def");
    fs::write(&def_path, dav1d_def_contents()).ok()?;
    let result = match platform {
        TargetPlatform::WindowsMsvc => {
            let out_lib = rel_dir.join("dav1d_generated.dll.lib");
            let machine_arg = format!("/MACHINE:{}", windows_msvc_machine(target_triple));
            let def_arg = format!("/DEF:{}", def_path.display());
            let out_arg = format!("/OUT:{}", out_lib.display());
            let mut ok = false;
            for tool in ["llvm-lib", "lib", "lib.exe"] {
                let _ = fs::remove_file(&out_lib);
                if let Ok(st) = Command::new(tool)
                    .arg("/NOLOGO")
                    .arg(&machine_arg)
                    .arg(&def_arg)
                    .arg(&out_arg)
                    .status()
                    && st.success()
                    && out_lib.is_file()
                {
                    ok = true;
                    break;
                }
            }
            if ok {
                Some(out_lib)
            } else {
                let _ = fs::remove_file(&out_lib);
                None
            }
        }
        TargetPlatform::WindowsGnu => {
            let out_lib = rel_dir.join("libdav1d_generated.dll.a");
            let machine = windows_gnu_machine(target_triple);
            let arch_tool = match machine {
                "arm64" => "aarch64-w64-mingw32-dlltool",
                "i386" => "i686-w64-mingw32-dlltool",
                _ => "x86_64-w64-mingw32-dlltool",
            };
            let mut ok = false;
            for tool in ["llvm-dlltool", arch_tool, "dlltool"] {
                let _ = fs::remove_file(&out_lib);
                if let Ok(st) = Command::new(tool)
                    .arg("-m")
                    .arg(machine)
                    .arg("-d")
                    .arg(&def_path)
                    .arg("-l")
                    .arg(&out_lib)
                    .status()
                    && st.success()
                    && out_lib.is_file()
                {
                    ok = true;
                    break;
                }
            }
            if ok {
                Some(out_lib)
            } else {
                let _ = fs::remove_file(&out_lib);
                None
            }
        }
        _ => None,
    };
    let _ = fs::remove_file(&def_path);
    result
}

enum InstallAction {
    CopyFile {
        src: PathBuf,
        dst: PathBuf,
    },
    WriteText {
        content: String,
        dst: PathBuf,
    },
    #[cfg_attr(not(unix), allow(dead_code))]
    Symlink {
        target_rel: String,
        dst: PathBuf,
    },
}

impl InstallAction {
    fn dst(&self) -> &Path {
        match self {
            Self::CopyFile { dst, .. }
            | Self::WriteText { dst, .. }
            | Self::Symlink { dst, .. } => dst,
        }
    }
}

fn print_usage() {
    eprintln!(
        "Kullanım: cargo run --locked --release -p av1oxide --example install_capi_prefix -- <prefix> [--target-dir <dir>] [--target <triple>]"
    );
}

fn normalize_lexical(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                let can_pop = out
                    .components()
                    .next_back()
                    .is_some_and(|c| matches!(c, Component::Normal(_)));
                if can_pop {
                    out.pop();
                } else if !out.is_absolute() {
                    out.push("..");
                }
            }
            Component::Normal(c) => out.push(c),
        }
    }
    out
}

fn absolutize(path: PathBuf) -> std::io::Result<PathBuf> {
    let joined = if path.is_absolute() {
        path
    } else {
        env::current_dir()?.join(path)
    };
    Ok(normalize_lexical(&joined))
}

fn is_root_path(path: &Path) -> bool {
    if path.parent().is_none() || path == Path::new("/") {
        return true;
    }
    if let Ok(canon) = fs::canonicalize(path)
        && (canon.parent().is_none() || canon == Path::new("/"))
    {
        return true;
    }
    false
}

fn escape_pkg_config_path(raw: &str) -> Result<String, String> {
    if raw.contains('\n') || raw.contains('\r') {
        return Err("önek yolu satır sonu karakteri içeremez".to_string());
    }
    if raw.contains('"') || raw.contains('\'') {
        return Err("önek yolu tırnak işareti içeremez".to_string());
    }
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            ' ' => out.push_str("\\ "),
            '\t' => out.push_str("\\\t"),
            '#' => out.push_str("\\#"),
            '$' => out.push_str("$$"),
            c => out.push(c),
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TargetPlatform {
    AppleMachO,
    LinuxAndroidElf,
    OtherUnixElf,
    WindowsMsvc,
    WindowsGnu,
}

fn detect_target_platform(target_triple: Option<&str>) -> TargetPlatform {
    if let Some(t) = target_triple {
        if t.contains("apple-darwin")
            || t.contains("apple-ios")
            || t.contains("apple-tvos")
            || t.contains("apple-watchos")
            || t.contains("apple-visionos")
        {
            TargetPlatform::AppleMachO
        } else if t.contains("windows-msvc") {
            TargetPlatform::WindowsMsvc
        } else if t.contains("windows") {
            TargetPlatform::WindowsGnu
        } else if t.contains("linux") || t.contains("android") {
            TargetPlatform::LinuxAndroidElf
        } else {
            TargetPlatform::OtherUnixElf
        }
    } else if cfg!(target_os = "macos") || cfg!(target_os = "ios") {
        TargetPlatform::AppleMachO
    } else if cfg!(all(windows, target_env = "msvc")) {
        TargetPlatform::WindowsMsvc
    } else if cfg!(windows) {
        TargetPlatform::WindowsGnu
    } else if cfg!(any(target_os = "linux", target_os = "android")) {
        TargetPlatform::LinuxAndroidElf
    } else {
        TargetPlatform::OtherUnixElf
    }
}

fn ensure_dir_candidate_ok(dir: &Path) -> Result<(), String> {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_dir() {
                Ok(())
            } else if meta.file_type().is_symlink() {
                match fs::metadata(dir) {
                    Ok(target_meta) if target_meta.is_dir() => Ok(()),
                    Ok(_) => Err(format!(
                        "hedef dizin yolu dizin olmayan bir sembolik bağdır (önek değiştirilmedi): {}",
                        dir.display()
                    )),
                    Err(e) => Err(format!(
                        "hedef dizin sembolik bağı çözümlenemedi (önek değiştirilmedi) ({}): {e}",
                        dir.display()
                    )),
                }
            } else {
                Err(format!(
                    "hedef dizin yolu mevcut bir dosyayla çakışıyor (önek değiştirilmedi): {}",
                    dir.display()
                ))
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!(
            "hedef dizin yolu incelenemedi (önek değiştirilmedi) ({}): {e}",
            dir.display()
        )),
    }
}

fn ensure_file_target_not_dir(path: &Path) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_dir() {
                Err(format!(
                    "hedef yolda beklenmeyen dizin çakışması var (önek değiştirilmedi): {}",
                    path.display()
                ))
            } else {
                Ok(())
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!(
            "hedef yol incelenemedi (önek değiştirilmedi) ({}): {e}",
            path.display()
        )),
    }
}

fn sibling_temp_path(dst: &Path, tag: &str, pid: u32, idx: usize) -> Result<PathBuf, String> {
    let parent = dst.parent().ok_or_else(|| {
        format!(
            "hedef yolun ebeveyn dizini belirlenemedi: {}",
            dst.display()
        )
    })?;
    let name = dst
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("hedef dosya adı geçerli UTF-8 değil: {}", dst.display()))?;
    Ok(parent.join(format!(".av1oxide_{tag}_{pid}_{idx}_{name}")))
}

fn copy_file_streaming(src: &Path, dst: &Path) -> std::io::Result<()> {
    let mut reader = fs::File::open(src)?;
    let src_meta = reader.metadata()?;
    let mut writer = fs::File::create(dst)?;
    std::io::copy(&mut reader, &mut writer)?;
    writer.sync_data()?;
    fs::set_permissions(dst, src_meta.permissions())?;
    Ok(())
}

fn stage_action(
    action: &InstallAction,
    stage_path: &Path,
    prior_actions: &[InstallAction],
    prior_staged: &[PathBuf],
) -> Result<(), String> {
    if fs::symlink_metadata(stage_path).is_ok() {
        let _ = fs::remove_file(stage_path);
    }
    #[cfg(unix)]
    let _ = (prior_actions, prior_staged);
    let res = match action {
        InstallAction::CopyFile { src, .. } => copy_file_streaming(src, stage_path).map_err(|e| {
            format!(
                "{} -> {} sahnelenemedi: {e}",
                src.display(),
                stage_path.display()
            )
        }),
        InstallAction::WriteText { content, .. } => fs::write(stage_path, content)
            .map_err(|e| format!("{} sahnelenemedi: {e}", stage_path.display())),
        InstallAction::Symlink { target_rel, dst } => {
            #[cfg(unix)]
            {
                let _ = dst;
                std::os::unix::fs::symlink(target_rel, stage_path).map_err(|e| {
                    format!("{} sembolik bağı sahnelenemedi: {e}", stage_path.display())
                })
            }
            #[cfg(not(unix))]
            {
                let target_dst = dst
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join(target_rel);
                let src = prior_actions
                    .iter()
                    .zip(prior_staged.iter())
                    .rev()
                    .find(|(act, _)| act.dst() == target_dst)
                    .map(|(_, stg)| stg.clone())
                    .unwrap_or(target_dst);
                copy_file_streaming(&src, stage_path).map_err(|e| {
                    format!(
                        "{} -> {} kopyalanamadı: {e}",
                        src.display(),
                        stage_path.display()
                    )
                })
            }
        }
    };
    if res.is_err() {
        let _ = fs::remove_file(stage_path);
    }
    res
}

fn rollback_transaction(
    activated: &[PathBuf],
    backups: &[(PathBuf, PathBuf)],
    staged: &[PathBuf],
    created_dirs: &[PathBuf],
) {
    for dst in activated.iter().rev() {
        let _ = fs::remove_file(dst);
    }
    for (dst, bak) in backups.iter().rev() {
        let _ = fs::rename(bak, dst);
    }
    for stage_path in staged {
        let _ = fs::remove_file(stage_path);
    }
    for dir in created_dirs.iter().rev() {
        let _ = fs::remove_dir(dir);
    }
}

fn execute_transactional_install(
    required_dirs: &[PathBuf],
    actions: &[InstallAction],
) -> Result<(), String> {
    // 1. Ön-doğrulama: tek bir bayt yazmadan veya dizin oluşturmadan tüm yolları denetle.
    for dir in required_dirs {
        ensure_dir_candidate_ok(dir)?;
    }
    for action in actions {
        ensure_file_target_not_dir(action.dst())?;
    }

    // 2. Eksik dizinleri (gerekiyorsa `<prefix>` üst ata dizinleri dahil) oluştur ve geri alma için kaydet.
    let mut all_dirs: Vec<PathBuf> = Vec::new();
    if let Some(first_dir) = required_dirs.first() {
        let mut missing_ancestors: Vec<PathBuf> = Vec::new();
        let mut cur = first_dir.parent();
        while let Some(p) = cur {
            if fs::symlink_metadata(p).is_ok() {
                ensure_dir_candidate_ok(p)?;
                break;
            }
            missing_ancestors.push(p.to_path_buf());
            cur = p.parent();
        }
        for anc in missing_ancestors.into_iter().rev() {
            all_dirs.push(anc);
        }
    }
    all_dirs.extend(required_dirs.iter().cloned());

    let mut created_dirs: Vec<PathBuf> = Vec::new();
    for dir in &all_dirs {
        if fs::symlink_metadata(dir).is_err() {
            if let Err(e) = fs::create_dir(dir) {
                for created in created_dirs.iter().rev() {
                    let _ = fs::remove_dir(created);
                }
                return Err(format!(
                    "hedef dizin oluşturulamadı ({}): {e}",
                    dir.display()
                ));
            }
            created_dirs.push(dir.clone());
        }
    }

    // 3. Sahneleme: tüm yeni dosyaları ve bağları aynı dizinde geçici kardeş adlarla hazırla.
    let pid = std::process::id();
    let mut staged_paths: Vec<PathBuf> = Vec::with_capacity(actions.len());
    for (idx, action) in actions.iter().enumerate() {
        let stage_path = match sibling_temp_path(action.dst(), "stage", pid, idx) {
            Ok(p) => p,
            Err(err) => {
                rollback_transaction(&[], &[], &staged_paths, &created_dirs);
                return Err(err);
            }
        };
        staged_paths.push(stage_path.clone());
        if let Err(err) = stage_action(action, &stage_path, &actions[..idx], &staged_paths[..idx]) {
            rollback_transaction(&[], &[], &staged_paths, &created_dirs);
            return Err(err);
        }
    }

    // 4. Atomik devreye alma: mevcut hedefleri yedekleyip sahnelenmiş dosyaları `rename` ile geçir.
    let mut backups: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut activated: Vec<PathBuf> = Vec::new();
    for (idx, (action, stage_path)) in actions.iter().zip(staged_paths.iter()).enumerate() {
        let dst = action.dst();
        match fs::symlink_metadata(dst) {
            Ok(meta) => {
                if meta.file_type().is_dir() {
                    rollback_transaction(&activated, &backups, &staged_paths, &created_dirs);
                    return Err(format!(
                        "hedef yolda beklenmeyen dizin çakışması var (geri alındı): {}",
                        dst.display()
                    ));
                }
                let bak_path = match sibling_temp_path(dst, "bak", pid, idx) {
                    Ok(p) => p,
                    Err(err) => {
                        rollback_transaction(&activated, &backups, &staged_paths, &created_dirs);
                        return Err(err);
                    }
                };
                if fs::symlink_metadata(&bak_path).is_ok() {
                    let _ = fs::remove_file(&bak_path);
                }
                if let Err(e) = fs::rename(dst, &bak_path) {
                    rollback_transaction(&activated, &backups, &staged_paths, &created_dirs);
                    return Err(format!(
                        "mevcut hedef yedeklenemedi (geri alındı) ({}): {e}",
                        dst.display()
                    ));
                }
                backups.push((dst.to_path_buf(), bak_path));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                rollback_transaction(&activated, &backups, &staged_paths, &created_dirs);
                return Err(format!(
                    "hedef yol incelenemedi (geri alındı) ({}): {e}",
                    dst.display()
                ));
            }
        }
        if let Err(e) = fs::rename(stage_path, dst) {
            rollback_transaction(&activated, &backups, &staged_paths, &created_dirs);
            return Err(format!(
                "{} -> {} devreye alınamadı (geri alındı): {e}",
                stage_path.display(),
                dst.display()
            ));
        }
        activated.push(dst.to_path_buf());
    }

    // 5. İşlem tamamlandı: geçici yedekleri temizle.
    for (_, bak_path) in backups {
        let _ = fs::remove_file(bak_path);
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let mut prefix_arg: Option<PathBuf> = None;
    let mut target_dir_arg: Option<PathBuf> = None;
    let mut target_triple_arg: Option<String> = None;
    let mut args = env::args().skip(1);

    while let Some(arg) = args.next() {
        if let Some(val) = arg.strip_prefix("--target-dir=") {
            if val.trim().is_empty() {
                return Err("--target-dir bayrağı boş olamaz".to_string());
            }
            target_dir_arg = Some(PathBuf::from(val));
            continue;
        }
        if let Some(val) = arg.strip_prefix("--target=") {
            if val.trim().is_empty() {
                return Err("--target bayrağı boş olamaz".to_string());
            }
            target_triple_arg = Some(val.to_string());
            continue;
        }
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--target-dir" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--target-dir bayrağı bir dizin yolu gerektirir".to_string())?;
                if val.trim().is_empty() {
                    return Err("--target-dir bayrağı boş olamaz".to_string());
                }
                target_dir_arg = Some(PathBuf::from(val));
            }
            "--target" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--target bayrağı bir hedef üçlüsü gerektirir".to_string())?;
                if val.trim().is_empty() {
                    return Err("--target bayrağı boş olamaz".to_string());
                }
                target_triple_arg = Some(val);
            }
            other if other.starts_with('-') => {
                return Err(format!("bilinmeyen seçenek: {other}"));
            }
            positional => {
                if positional.trim().is_empty() {
                    return Err("hedef <prefix> dizini boş olamaz".to_string());
                }
                if prefix_arg.is_some() {
                    return Err(format!("beklenmeyen ek konum argümanı: {positional}"));
                }
                prefix_arg = Some(PathBuf::from(positional));
            }
        }
    }

    if target_triple_arg.is_none()
        && let Ok(env_target) = env::var("CARGO_BUILD_TARGET")
        && !env_target.trim().is_empty()
    {
        target_triple_arg = Some(env_target.trim().to_string());
    }

    let prefix = absolutize(
        prefix_arg
            .ok_or_else(|| "hedef <prefix> dizini zorunludur (yardım için --help)".to_string())?,
    )
    .map_err(|e| format!("önek yolu çözümlenemedi: {e}"))?;
    if is_root_path(&prefix) {
        return Err(format!(
            "güvenlik nedeniyle kök dizin (<prefix> = {}) hedef önek olarak kullanılamaz",
            prefix.display()
        ));
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .unwrap_or(manifest_dir.as_path())
        .to_path_buf();
    let header_src_dir = manifest_dir.join("include").join("dav1d");

    let target_dir = match target_dir_arg {
        Some(td) => absolutize(td).map_err(|e| format!("target-dir yolu çözümlenemedi: {e}"))?,
        None => workspace_root.join("target").join("capi_prefix"),
    };

    let platform = detect_target_platform(target_triple_arg.as_deref());
    let (soname, link_args, built_cdylib, built_staticlib, libs_private): (
        String,
        Vec<String>,
        &str,
        &str,
        &str,
    ) = match platform {
        TargetPlatform::AppleMachO => (
            format!("libdav1d.{DAV1D_SOVER}.dylib"),
            vec![
                "-C".to_string(),
                format!("link-arg=-Wl,-install_name,@rpath/libdav1d.{DAV1D_SOVER}.dylib"),
            ],
            "libav1oxide.dylib",
            "libav1oxide.a",
            "-lpthread -lm",
        ),
        TargetPlatform::LinuxAndroidElf => (
            format!("libdav1d.so.{DAV1D_SOVER}"),
            vec![
                "-C".to_string(),
                format!("link-arg=-Wl,-soname,libdav1d.so.{DAV1D_SOVER}"),
            ],
            "libav1oxide.so",
            "libav1oxide.a",
            "-lpthread -ldl -lm",
        ),
        TargetPlatform::OtherUnixElf => (
            format!("libdav1d.so.{DAV1D_SOVER}"),
            vec![
                "-C".to_string(),
                format!("link-arg=-Wl,-soname,libdav1d.so.{DAV1D_SOVER}"),
            ],
            "libav1oxide.so",
            "libav1oxide.a",
            "-lpthread -lm",
        ),
        TargetPlatform::WindowsMsvc => (
            "dav1d.dll".to_string(),
            Vec::new(),
            "av1oxide.dll",
            "av1oxide.lib",
            "-ladvapi32 -lbcrypt -lkernel32 -lntdll -luserenv -lws2_32",
        ),
        TargetPlatform::WindowsGnu => (
            "dav1d.dll".to_string(),
            Vec::new(),
            "av1oxide.dll",
            "libav1oxide.a",
            "-ladvapi32 -lbcrypt -lkernel32 -lntdll -luserenv -lws2_32",
        ),
    };

    // Derlemeye başlamadan önce hedef yolları hızlıca ön-doğrula.
    let inc_root = prefix.join("include");
    let inc_dst = inc_root.join("dav1d");
    let lib_dst = prefix.join("lib");
    let pc_dst = lib_dst.join("pkgconfig");
    let required_dirs = vec![
        prefix.clone(),
        inc_root,
        inc_dst.clone(),
        lib_dst.clone(),
        pc_dst.clone(),
    ];

    let prefix_str = prefix
        .to_str()
        .ok_or_else(|| "önek yolu geçerli UTF-8 değil".to_string())?;
    let escaped_prefix = escape_pkg_config_path(prefix_str)?;
    let pc_content = format!(
        "prefix={escaped_prefix}\n\
exec_prefix=${{prefix}}\n\
libdir=${{exec_prefix}}/lib\n\
includedir=${{prefix}}/include\n\
\n\
Name: libdav1d\n\
Description: AV1 decoding library (libdav1d {DAV1D_PC_VERSION} / API {DAV1D_API_VERSION} drop-in via av1oxide)\n\
Version: {DAV1D_PC_VERSION}\n\
Libs: -L${{libdir}} -ldav1d\n\
Libs.private: {libs_private}\n\
Cflags: -I${{includedir}}\n"
    );

    let rel_dir = match target_triple_arg.as_deref() {
        Some(triple) => target_dir.join(triple).join("release"),
        None => target_dir.join("release"),
    };
    let cdylib_src = rel_dir.join(built_cdylib);
    let static_src = rel_dir.join(built_staticlib);

    let mut actions: Vec<InstallAction> = Vec::new();
    for hdr in HEADER_NAMES {
        let src = header_src_dir.join(hdr);
        if !src.is_file() {
            return Err(format!("eksik C başlık dosyası: {}", src.display()));
        }
        actions.push(InstallAction::CopyFile {
            src,
            dst: inc_dst.join(hdr),
        });
    }

    match platform {
        TargetPlatform::AppleMachO => {
            actions.push(InstallAction::CopyFile {
                src: cdylib_src.clone(),
                dst: lib_dst.join(&soname),
            });
            actions.push(InstallAction::Symlink {
                target_rel: soname.clone(),
                dst: lib_dst.join("libdav1d.dylib"),
            });
        }
        TargetPlatform::LinuxAndroidElf | TargetPlatform::OtherUnixElf => {
            let full_so = format!("libdav1d.so.{DAV1D_API_VERSION}");
            actions.push(InstallAction::CopyFile {
                src: cdylib_src.clone(),
                dst: lib_dst.join(&full_so),
            });
            actions.push(InstallAction::Symlink {
                target_rel: full_so,
                dst: lib_dst.join(&soname),
            });
            actions.push(InstallAction::Symlink {
                target_rel: soname.clone(),
                dst: lib_dst.join("libdav1d.so"),
            });
        }
        TargetPlatform::WindowsMsvc | TargetPlatform::WindowsGnu => {
            actions.push(InstallAction::CopyFile {
                src: cdylib_src.clone(),
                dst: lib_dst.join(&soname),
            });
        }
    }

    let installed_static_name = if platform == TargetPlatform::WindowsMsvc {
        "dav1d.lib"
    } else {
        "libdav1d.a"
    };
    actions.push(InstallAction::CopyFile {
        src: static_src.clone(),
        dst: lib_dst.join(installed_static_name),
    });
    actions.push(InstallAction::WriteText {
        content: pc_content,
        dst: pc_dst.join("dav1d.pc"),
    });

    let windows_import_lib: Option<(PathBuf, PathBuf)> = match platform {
        TargetPlatform::WindowsMsvc => Some((
            rel_dir.join("av1oxide.dll.lib"),
            lib_dst.join("dav1d.dll.lib"),
        )),
        TargetPlatform::WindowsGnu => Some((
            rel_dir.join("libav1oxide.dll.a"),
            lib_dst.join("libdav1d.dll.a"),
        )),
        _ => None,
    };

    // Derleme öncesinde de dizin/çakışma doğrulaması yap ki hatalı önekte boşuna derlenmesin.
    for dir in &required_dirs {
        ensure_dir_candidate_ok(dir)?;
    }
    for action in &actions {
        ensure_file_target_not_dir(action.dst())?;
    }
    if let Some((_, ref imp_dst)) = windows_import_lib {
        ensure_file_target_not_dir(imp_dst)?;
        ensure_file_target_not_dir(&lib_dst.join(built_cdylib))?;
    }

    let cargo_bin = env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let mut cmd = Command::new(&cargo_bin);
    cmd.current_dir(&workspace_root)
        .arg("rustc")
        .arg("--locked")
        .arg("-p")
        .arg("av1oxide")
        .arg("--release")
        .arg("--features")
        .arg("capi")
        .arg("--target-dir")
        .arg(&target_dir);
    if let Some(ref triple) = target_triple_arg {
        cmd.arg("--target").arg(triple);
    }
    cmd.arg("--crate-type")
        .arg("cdylib")
        .arg("--crate-type")
        .arg("staticlib");
    if !link_args.is_empty() {
        cmd.arg("--");
        for arg in &link_args {
            cmd.arg(arg);
        }
    }

    let status = cmd
        .status()
        .map_err(|e| format!("cargo rustc başlatılamadı: {e}"))?;
    if !status.success() {
        return Err(format!("cargo rustc başarısız oldu: {status}"));
    }

    if !cdylib_src.is_file() {
        return Err(format!(
            "derlenen paylaşımlı kütüphane bulunamadı: {}",
            cdylib_src.display()
        ));
    }
    if !static_src.is_file() {
        return Err(format!(
            "derlenen statik kütüphane bulunamadı: {}",
            static_src.display()
        ));
    }
    let mut temp_gen_imp: Option<PathBuf> = None;
    if let Some((imp_src, imp_dst)) = windows_import_lib {
        if let Some(gen_imp) =
            try_generate_windows_import_lib(platform, target_triple_arg.as_deref(), &rel_dir)
        {
            temp_gen_imp = Some(gen_imp.clone());
            actions.push(InstallAction::CopyFile {
                src: gen_imp,
                dst: imp_dst,
            });
        } else if imp_src.is_file() {
            actions.push(InstallAction::CopyFile {
                src: imp_src,
                dst: imp_dst,
            });
            // `lib.exe` / `dlltool` bulunamayan çapraz derleme ortamlarında ham import
            // kütüphanesinin PE tablosu `av1oxide.dll` adına referans verebileceğinden
            // çalışma zamanı yükleyicisi için `av1oxide.dll` kopyası da `dav1d.dll` yanına kurulur.
            actions.push(InstallAction::CopyFile {
                src: cdylib_src.clone(),
                dst: lib_dst.join(built_cdylib),
            });
        }
    }

    let install_res = execute_transactional_install(&required_dirs, &actions);
    if let Some(p) = temp_gen_imp {
        let _ = fs::remove_file(p);
    }
    install_res?;

    println!(
        "av1oxide v{} drop-in libdav1d ({} / API {}) öneki kuruldu: {}",
        av1oxide::VERSION,
        DAV1D_PC_VERSION,
        DAV1D_API_VERSION,
        prefix.display()
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("hata: {msg}");
            ExitCode::FAILURE
        }
    }
}
