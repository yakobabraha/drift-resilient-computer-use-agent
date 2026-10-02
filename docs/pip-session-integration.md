# PiP isolated-session integration

## What “PiP” means here

Its a small host window containing a
second Windows desktop session. The CUA observes and controls that child
desktop while the user's normal desktop remains separate. This prevents the
agent's mouse and keyboard actions from taking over the user's main session.

The reused implementation has four layers:

1. `PipHost.exe` is a C# WinForms host around Microsoft's RDP ActiveX control.
2. `coordinator.py` enables/creates a Windows child session and starts Python
   inside it with `CreateProcessAsUser`.
3. `child_env.py` serves JSON requests over a Windows named pipe.
4. `host_rpc.py` sends `observe`, `execute_commands`, state, and lifecycle RPCs.

The thesis-side adapter is `resilient_cua/pip_session.py`. Its `local` mode
starts the same child environment and named-pipe protocol in the current user
session. Its `coordinator` mode selects the real isolated child-session path.

## Current status on this computer

The implementation exists and the named-pipe server starts successfully. The
probe found these blockers for real isolation:

- Windows 10 Home (`EditionID=Core`); the upstream implementation requires
  Windows Pro or Enterprise child-session support.
- no .NET SDK, so `PipHost.exe` cannot currently be built;
- the current shell is not elevated;
- WTS child sessions are disabled and no child session is active.

Therefore the correct current development path is `--mode local`. This has the
same RPC and action/observation contract, but it does **not** provide isolation.
Run it from a normal interactive PowerShell window so Windows permits desktop
capture:

```powershell
.venv\Scripts\python.exe demos\pip_session_smoke.py --mode local
```

The Codex background terminal can start and ping the named-pipe child, but
Windows denies screen capture there because it is not an interactive desktop.

## What was reused and adapted

The complete upstream `third_party/pip_child_session` implementation was copied
from the private `private-upstream` repository. The local copy keeps its C# host, coordinator,
named-pipe RPC, observation code, tests, examples, and documentation.

Small thesis-specific changes make the direct backend usable without importing
the whole UFO stack:

- local `Command`, `Result`, and target message types replace an unnecessary
  dependency on `aip.messages`;
- `click_at`, `press_key`, and `wait` supplement the existing Notepad open/type
  smoke actions;
- `PipDesktopEnvironment` translates the thesis `Action` and `Observation`
  models to and from the named-pipe protocol.

The full Microsoft Access backend still depends on the upstream UFO repository
and its Access dispatcher. The generic direct backend now stands alone.

## What remains for real PiP

1. Use a Windows Pro/Enterprise machine (or upgrade this host).
2. Install the .NET 8 SDK and build `third_party/pip_child_session/host/PipHost.csproj`.
3. Run the coordinator setup once as Administrator to enable WTS child sessions.
4. Configure the Windows credentials required to create the child session.
5. Run the same smoke demo with `--mode coordinator`.
6. Add application-specific success checks. An accepted click/type RPC proves
   action delivery, not that an enterprise task's final state is correct.

## Provenance

The upstream repository is Microsoft copyright and MIT licensed; its license
is preserved as `third_party/pip_child_session/UPSTREAM_LICENSE.txt`. Exact
provenance and the local integration boundary are recorded in
`third_party/pip_child_session/VENDOR.md`.
