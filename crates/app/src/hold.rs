//! Holding a tab: ending its process to give the memory back, while the tab
//! stays in the rail with its name, its last screen and the Claude
//! conversation it comes back to.
//!
//! An idle Claude Code session holds hundreds of megabytes and its MCP
//! servers more, and a dozen left open for a day are what push a laptop into
//! swap. Stopping one (SIGSTOP) frees nothing; only an exit does. A held tab
//! is the state every tab is in after a restart — no shell yet, scrollback
//! saved, conversation recorded — so coming back is the restore path that
//! already exists: start the shell, type the resume.
//!
//! What a hold must not leave behind is the dev server Claude started for
//! it. Those were started in the background, detached from the terminal, so
//! the hangup that ends the shell does not reach them, and they would run on
//! with nobody to use them. So the servers under the tab are found first,
//! and the hold asks before stopping them.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use eframe::egui::{self, Align2, Color32, FontId, RichText};
use giverny_core::tabs::TabId;

use crate::{Action, App};

/// A process under a tab that is listening for connections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Server {
    pub tab: TabId,
    pub pid: u32,
    pub name: String,
    pub ports: Vec<u16>,
}

impl Server {
    /// `vite :5173`, `node :3000 :3001`.
    pub fn label(&self) -> String {
        let ports: Vec<String> = self.ports.iter().map(|p| format!(":{p}")).collect();
        format!("{} {}", self.name, ports.join(" "))
    }
}

/// A hold waiting on an answer: what to do with the servers it found, and
/// whether to end a Claude that looks mid-turn.
pub struct Prompt {
    pub tabs: Vec<TabId>,
    pub servers: Vec<Server>,
    /// Those of `tabs` whose Claude looks busy or waiting on an answer. It
    /// may not be: an Esc ends a turn without the hook that says so, and the
    /// tab keeps looking busy. So this asks rather than refuses.
    pub busy: Vec<TabId>,
    /// When it opened, for its entrance.
    pub since: Instant,
}

/// Every process below `roots`, by walking the process table's parent links.
fn descendants(roots: &[u32]) -> HashMap<u32, String> {
    use sysinfo::{ProcessRefreshKind, ProcessesToUpdate, System};
    let mut sys = System::new();
    sys.refresh_processes_specifics(
        ProcessesToUpdate::All,
        true,
        ProcessRefreshKind::nothing().with_cmd(sysinfo::UpdateKind::Always),
    );
    let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
    for (pid, p) in sys.processes() {
        if let Some(parent) = p.parent() {
            children
                .entry(parent.as_u32())
                .or_default()
                .push(pid.as_u32());
        }
    }
    let mut found = HashMap::new();
    let mut stack: Vec<u32> = roots.to_vec();
    let mut seen: HashSet<u32> = HashSet::new();
    while let Some(pid) = stack.pop() {
        for &child in children.get(&pid).map(Vec::as_slice).unwrap_or(&[]) {
            if !seen.insert(child) {
                continue;
            }
            let name = sys
                .process(sysinfo::Pid::from_u32(child))
                .map(display_name)
                .unwrap_or_default();
            found.insert(child, name);
            stack.push(child);
        }
    }
    found
}

/// What a server is called in the question: the tool, not the runtime. A
/// vite dev server is a `node …/vite` process, and "node" says nothing.
fn display_name(p: &sysinfo::Process) -> String {
    let name = p.name().to_string_lossy().into_owned();
    if !matches!(
        name.as_str(),
        "node" | "bun" | "deno" | "python" | "python3"
    ) {
        return name;
    }
    p.cmd()
        .iter()
        .skip(1)
        .map(|a| a.to_string_lossy())
        .find(|a| !a.starts_with('-'))
        .and_then(|script| {
            let base = script.rsplit('/').next()?.to_string();
            let base = base.trim_end_matches(".js").trim_end_matches(".mjs");
            (!base.is_empty()).then(|| base.to_string())
        })
        .unwrap_or(name)
}

/// The listening servers under each of `shells` (tab, shell pid).
#[cfg(unix)]
pub fn servers_under(shells: &[(TabId, u32)]) -> Vec<Server> {
    let mut servers = Vec::new();
    for &(tab, shell) in shells {
        let procs = descendants(&[shell]);
        if procs.is_empty() {
            continue;
        }
        let pids: Vec<String> = procs.keys().map(u32::to_string).collect();
        // Only these processes, only TCP listeners, numbers not names.
        let Ok(out) = std::process::Command::new("lsof")
            .args(["-nP", "-a", "-iTCP", "-sTCP:LISTEN", "-Fpn", "-p"])
            .arg(pids.join(","))
            .output()
        else {
            tracing::warn!("hold: lsof did not run; servers under {tab:?} not looked for");
            continue;
        };
        for (pid, ports) in parse_lsof(&String::from_utf8_lossy(&out.stdout)) {
            // Claude listens on a port of its own, for its editor link. It
            // is what is being held, not a server it left behind.
            if procs.get(&pid).is_some_and(|n| n == "claude") {
                continue;
            }
            servers.push(Server {
                tab,
                pid,
                name: procs.get(&pid).cloned().unwrap_or_default(),
                ports,
            });
        }
    }
    servers
}

#[cfg(not(unix))]
pub fn servers_under(_shells: &[(TabId, u32)]) -> Vec<Server> {
    Vec::new()
}

/// `lsof -F pn` output: a `p<pid>` line, then an `n<address>` line for each
/// of its sockets. Ports per pid, each once, in order.
pub fn parse_lsof(out: &str) -> Vec<(u32, Vec<u16>)> {
    let mut result: Vec<(u32, Vec<u16>)> = Vec::new();
    for line in out.lines() {
        if let Some(pid) = line.strip_prefix('p') {
            if let Ok(pid) = pid.parse() {
                result.push((pid, Vec::new()));
            }
        } else if let Some(addr) = line.strip_prefix('n')
            && let Some((_, port)) = addr.rsplit_once(':')
            && let Ok(port) = port.parse::<u16>()
            && let Some((_, ports)) = result.last_mut()
            && !ports.contains(&port)
        {
            ports.push(port);
        }
    }
    result.retain(|(_, ports)| !ports.is_empty());
    result
}

/// What to end when `shell`'s tab is held: every process below it, except
/// `keep` — the servers the user chose to leave running — and what they
/// started.
pub fn to_end(shell: u32, keep: &[Server]) -> Vec<u32> {
    let all = descendants(&[shell]);
    let kept_roots: Vec<u32> = keep.iter().map(|s| s.pid).collect();
    let mut kept: HashSet<u32> = kept_roots.iter().copied().collect();
    if !kept_roots.is_empty() {
        kept.extend(descendants(&kept_roots).into_keys());
    }
    all.into_keys().filter(|p| !kept.contains(p)).collect()
}

/// Remove the registry entries of the Claudes `pids` that were ended.
///
/// A Claude that exits by itself removes its own. One that was made to has
/// not, and its process can linger in the table, exiting, for a long while —
/// long enough for the resume's guard against two Claudes on one transcript
/// to find the old one still "live" and refuse, which left a held tab
/// opening on a bare shell.
pub fn forget(config_dirs: &[std::path::PathBuf], pids: &[u32]) {
    for dir in config_dirs {
        let sessions = dir.join("sessions");
        let Ok(entries) = std::fs::read_dir(&sessions) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Some(pid) = std::fs::read(&path)
                .ok()
                .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
                .and_then(|v| v.get("pid")?.as_u64())
                .map(|p| p as u32)
            else {
                continue;
            };
            if !pids.contains(&pid) {
                continue;
            }
            tracing::info!("hold: removing the registry entry of ended claude {pid}");
            let _ = std::fs::remove_file(&path);
            // Its `<pid>.<hash>.key` beside it.
            if let Some(name) = path.file_stem().and_then(|n| n.to_str())
                && let Ok(all) = std::fs::read_dir(&sessions)
            {
                for other in all.flatten() {
                    let n = other.file_name();
                    let n = n.to_string_lossy();
                    if n.starts_with(&format!("{name}.")) && n.ends_with(".key") {
                        let _ = std::fs::remove_file(other.path());
                    }
                }
            }
        }
    }
}

/// Ask `pids` to exit.
pub fn terminate(pids: &[u32]) {
    signal("-TERM", pids);
}

/// Wait a few seconds for `pids` to go, then kill what is left.
pub fn reap(pids: &[u32]) {
    for _ in 0..20 {
        if !pids.iter().any(|&p| alive(p)) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    let left: Vec<u32> = pids.iter().copied().filter(|&p| alive(p)).collect();
    if !left.is_empty() {
        tracing::warn!("hold: {left:?} ignored SIGTERM; killing");
        signal("-KILL", &left);
    }
}

#[cfg(unix)]
fn alive(pid: u32) -> bool {
    std::process::Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

#[cfg(not(unix))]
fn alive(_pid: u32) -> bool {
    false
}

#[cfg(unix)]
fn signal(sig: &str, pids: &[u32]) {
    if pids.is_empty() {
        return;
    }
    let _ = std::process::Command::new("kill")
        .arg(sig)
        .args(pids.iter().map(u32::to_string))
        .stderr(std::process::Stdio::null())
        .status();
}

#[cfg(not(unix))]
fn signal(_sig: &str, _pids: &[u32]) {}

/// Stop the servers: SIGTERM, which every dev server handles by closing.
pub fn stop(servers: &[Server]) {
    #[cfg(unix)]
    for s in servers {
        tracing::info!("hold: stopping {} (pid {})", s.label(), s.pid);
        let _ = std::process::Command::new("kill")
            .args(["-TERM", &s.pid.to_string()])
            .status();
    }
    #[cfg(not(unix))]
    let _ = servers;
}

/// How far into its entrance a prompt opened `since` ago is, 0 to 1, easing
/// out: quick at first, settling.
fn entrance(since: Instant) -> f32 {
    let t = (since.elapsed().as_secs_f32() / 0.28).min(1.0);
    1.0 - (1.0 - t).powi(3)
}

/// The question a hold with servers under it, or a busy Claude, asks.
///
/// Drawn to be seen: the window behind dims, the card slides in at the middle
/// of the screen under a pulsing amber outline, and the answer that does what
/// was asked for is the filled one. A hold that quietly waited for an answer
/// off to one side read as nothing having happened.
pub fn prompt_ui(app: &mut App, ctx: &egui::Context) -> Vec<Action> {
    let mut actions = Vec::new();
    let Some(prompt) = app.hold_prompt.as_ref() else {
        return actions;
    };
    let c = app.chrome;
    let t = entrance(prompt.since);
    let beat = (ctx.input(|i| i.time) as f32 * 3.2).sin() * 0.5 + 0.5;
    // The animation and the pulse are why this asks for frames.
    ctx.request_repaint();

    let what = if prompt.tabs.len() == 1 {
        let title = app
            .ws
            .tab(prompt.tabs[0])
            .map(|t| t.display_title(&app.cfg.titles))
            .unwrap_or_default();
        format!("Hold \u{201c}{title}\u{201d}?")
    } else {
        format!("Hold {} sessions?", prompt.tabs.len())
    };

    // The dimming behind, which also keeps clicks from reaching what it covers.
    let screen = ctx.content_rect();
    egui::Area::new(egui::Id::unique("giverny-hold-scrim"))
        .order(egui::Order::Foreground)
        .fixed_pos(screen.min)
        .show(ctx, |ui| {
            let (rect, _) = ui.allocate_exact_size(screen.size(), egui::Sense::click_and_drag());
            ui.painter()
                .rect_filled(rect, 0.0, Color32::from_black_alpha((150.0 * t) as u8));
        });

    let edge = lerp_color(c.amber, Color32::WHITE, beat * 0.35);
    let frame = egui::Frame::NONE
        .fill(c.panel)
        .stroke(egui::Stroke::new(2.0 + beat, edge))
        .corner_radius(10.0)
        .inner_margin(egui::Margin::same(20))
        .shadow(egui::Shadow {
            offset: [0, 6],
            blur: 36,
            spread: (4.0 + beat * 6.0) as u8,
            color: c.amber.gamma_multiply(0.22 + 0.18 * beat),
        });

    let mut answer: Option<Option<bool>> = None;
    egui::Window::new("giverny-hold")
        .order(egui::Order::Tooltip)
        .title_bar(false)
        .resizable(false)
        .collapsible(false)
        .frame(frame)
        // Slides down into the middle as it fades in.
        .anchor(Align2::CENTER_CENTER, [0.0, -40.0 * (1.0 - t)])
        .show(ctx, |ui| {
            ui.set_opacity(t);
            ui.set_width(440.0);
            ui.horizontal(|ui| {
                // A pause mark: two bars in a ring.
                let (rect, _) =
                    ui.allocate_exact_size(egui::vec2(34.0, 34.0), egui::Sense::hover());
                let p = ui.painter();
                p.circle_filled(rect.center(), 17.0, c.amber.gamma_multiply(0.22));
                p.circle_stroke(rect.center(), 17.0, egui::Stroke::new(2.0, c.amber));
                for dx in [-4.5, 4.5] {
                    p.rect_filled(
                        egui::Rect::from_center_size(
                            rect.center() + egui::vec2(dx, 0.0),
                            egui::vec2(4.0, 14.0),
                        ),
                        1.5,
                        c.amber,
                    );
                }
                ui.add_space(6.0);
                ui.label(
                    RichText::new(what)
                        .font(FontId::proportional(20.0))
                        .strong()
                        .color(c.amber),
                );
            });
            ui.add_space(12.0);
            if !prompt.busy.is_empty() {
                ui.label(
                    RichText::new(
                        "Claude looks like it is in the middle of a turn, or waiting \
                         for your answer. Holding ends it: an unfinished turn is lost, \
                         the conversation before it is not.",
                    )
                    .font(FontId::proportional(14.0))
                    .color(c.poppy),
                );
                ui.add_space(10.0);
            }
            if !prompt.servers.is_empty() {
                ui.label(
                    RichText::new("Claude started these, and they keep running after it exits:")
                        .font(FontId::proportional(14.0)),
                );
                ui.add_space(6.0);
                egui::Frame::NONE
                    .fill(Color32::from_black_alpha(70))
                    .corner_radius(6.0)
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        for s in &prompt.servers {
                            let tab = app
                                .ws
                                .tab(s.tab)
                                .map(|t| t.display_title(&app.cfg.titles))
                                .unwrap_or_default();
                            let line = if prompt.tabs.len() > 1 {
                                format!("{}   ({tab})", s.label())
                            } else {
                                s.label()
                            };
                            ui.label(
                                RichText::new(line)
                                    .font(FontId::monospace(13.0))
                                    .color(c.green),
                            );
                        }
                    });
                ui.add_space(12.0);
            }
            ui.horizontal(|ui| {
                let primary = |text: &str| {
                    egui::Button::new(
                        RichText::new(text)
                            .font(FontId::proportional(14.0))
                            .strong()
                            .color(Color32::from_rgb(0x1a, 0x14, 0x08)),
                    )
                    .fill(c.amber)
                    .corner_radius(6.0)
                    .min_size(egui::vec2(0.0, 32.0))
                };
                let plain = |text: &str| {
                    egui::Button::new(RichText::new(text).font(FontId::proportional(14.0)))
                        .corner_radius(6.0)
                        .min_size(egui::vec2(0.0, 32.0))
                };
                if prompt.servers.is_empty() {
                    if ui.add(primary("Hold anyway")).clicked() {
                        answer = Some(Some(false));
                    }
                } else {
                    if ui.add(primary("Hold and stop them")).clicked() {
                        answer = Some(Some(true));
                    }
                    if ui.add(plain("Hold, keep them running")).clicked() {
                        answer = Some(Some(false));
                    }
                }
                if ui.add(plain("Cancel")).clicked() {
                    answer = Some(None);
                }
            });
            ui.add_space(4.0);
            ui.label(
                RichText::new("Enter: hold · Esc: cancel")
                    .font(FontId::proportional(11.5))
                    .color(c.dim),
            );
        });
    ctx.input(|i| {
        if i.key_pressed(egui::Key::Escape) {
            answer = Some(None);
        } else if i.key_pressed(egui::Key::Enter) {
            // What the filled button does: stop the servers if there are any.
            answer = Some(Some(!prompt.servers.is_empty()));
        }
    });
    if let Some(answer) = answer
        && let Some(prompt) = app.hold_prompt.take()
        && let Some(stop) = answer
    {
        actions.push(Action::FinishHold {
            tabs: prompt.tabs,
            servers: prompt.servers,
            stop,
        });
    }
    actions
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    a.lerp_to_gamma(b, t.clamp(0.0, 1.0))
}

/// What the held tab's caption says about servers it had running.
pub fn note(servers: &[Server], stopped: bool) -> Option<String> {
    if servers.is_empty() {
        return None;
    }
    let names: Vec<String> = servers.iter().map(Server::label).collect();
    Some(if stopped {
        format!("stopped {}", names.join(", "))
    } else {
        format!("left running {}", names.join(", "))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A real server two levels under a shell is found by its port. Needs
    /// `lsof` and `python3`, so it runs on request:
    /// `cargo test -p giverny hold -- --ignored`.
    #[cfg(unix)]
    #[test]
    #[ignore]
    fn finds_a_server_started_under_the_shell() {
        let mut shell = std::process::Command::new("sh")
            .args([
                "-c",
                "python3 -m http.server 48765 --bind 127.0.0.1 >/dev/null 2>&1 & wait",
            ])
            .spawn()
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1500));
        let found = servers_under(&[(TabId(7), shell.id())]);
        stop(&found);
        let _ = shell.kill();
        let _ = shell.wait();
        let server = found.iter().find(|s| s.ports.contains(&48765));
        assert!(server.is_some(), "found {found:?}");
        assert_eq!(server.unwrap().tab, TabId(7));
    }

    #[test]
    fn lsof_ports_group_under_their_process() {
        let out = "p4242\nn*:5173\nn[::1]:5173\np77\nn127.0.0.1:3000\nn127.0.0.1:3001\n";
        assert_eq!(
            parse_lsof(out),
            vec![(4242, vec![5173]), (77, vec![3000, 3001])]
        );
    }

    /// A process that ignores SIGTERM is killed, and one that exits is not
    /// waited for. Needs `sh`, so unix only.
    #[cfg(unix)]
    #[test]
    fn a_process_that_ignores_term_is_killed() {
        let mut stubborn = std::process::Command::new("sh")
            .args(["-c", "trap '' TERM; sleep 60"])
            .spawn()
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(300));
        let pid = stubborn.id();
        terminate(&[pid]);
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(alive(pid), "it should have survived the TERM");
        reap(&[pid]);
        assert!(stubborn.wait().is_ok());
        assert!(!alive(pid) || stubborn.try_wait().unwrap().is_some());
    }

    #[test]
    fn an_ended_claudes_registry_entry_is_removed_and_others_kept() {
        let dir = std::env::temp_dir().join(format!("giverny-hold-test-{}", std::process::id()));
        let sessions = dir.join("sessions");
        std::fs::create_dir_all(&sessions).unwrap();
        for (pid, sid) in [(3100, "aaa"), (3222, "bbb")] {
            std::fs::write(
                sessions.join(format!("{pid}.json")),
                format!(r#"{{"pid":{pid},"sessionId":"{sid}"}}"#),
            )
            .unwrap();
            std::fs::write(sessions.join(format!("{pid}.abcdef.key")), "k").unwrap();
        }
        forget(std::slice::from_ref(&dir), &[3100, 9999]);
        let mut left: Vec<String> = std::fs::read_dir(&sessions)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        left.sort();
        assert_eq!(left, ["3222.abcdef.key", "3222.json"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_process_with_no_port_is_no_server() {
        assert_eq!(parse_lsof("p1\np2\nn*:8080\n"), vec![(2, vec![8080])]);
        assert!(parse_lsof("").is_empty());
    }

    #[test]
    fn the_note_says_what_happened_to_them() {
        let s = Server {
            tab: TabId(1),
            pid: 9,
            name: "vite".into(),
            ports: vec![5173],
        };
        assert_eq!(
            note(std::slice::from_ref(&s), true).as_deref(),
            Some("stopped vite :5173")
        );
        assert_eq!(
            note(&[s], false).as_deref(),
            Some("left running vite :5173")
        );
        assert_eq!(note(&[], true), None);
    }
}
