# Moving slice files between the laptop and deepthinker

Only small text files cross the link. Frames stay on the laptop's drives.

| File | Written on | Read on |
|---|---|---|
| `outlines.jsonl` | laptop (`symsorter outline-export-contract`) | deepthinker |
| `sealed_surveys.txt` | deepthinker | laptop |
| `dropped_surveys.txt` | deepthinker (marine_objects config) | laptop |
| `<project>/project.json` | deepthinker (`marine-count slice-project`) | laptop |
| `<project>/review.jsonl` | laptop (Slice review window) | deepthinker |
| `project.local.json` | laptop only | never synced |

Each file has one writer, so nothing is edited on both sides.
Keep the folder outside both git repos.

## The link

The laptop reaches deepthinker through the Raspberry Pi Zero (`deepconnect`) and Tailscale.
Tailscale shows that link relayed through its Singapore server (`relay "sin"`), not direct,
which is why it is slow. Only the commands here are affected, not the file sizes.
If the Pi and deepthinker could reach each other directly over UDP, Tailscale would drop the relay.
`tailscale ping deepthinler` on the Pi shows whether the path is direct or `via DERP(sin)`.

These steps assume `ssh deepthinker` already works from the laptop (through the Pi with
`ProxyJump`, or however your `~/.ssh/config` sets it up).

## Option 1: `slices-sync` (works now, nothing to install)

```bash
# from the symsorter checkout on the laptop
scripts/slices-sync pull   # get sealed_surveys.txt and new project.json files
scripts/slices-sync push   # send outlines.jsonl and review.jsonl
```

Files go to `~/slices` on the laptop and `~/proj/slices` on deepthinker.
Change them with `SLICES_DIR`, `SLICES_REMOTE` and `SLICES_HOST`.
Point SymSorter at the laptop copy: `symsorter-gui --slice-project ~/slices/sample_r00`.

## Option 2: Syncthing through the SSH tunnel (if IT allows the app)

No firewall change is needed on either machine: the laptop only makes its usual outgoing SSH
connection, and Syncthing talks through it.

1. **deepthinker:** run Syncthing as your user. In its settings, set the listen address to
   `tcp://127.0.0.1:22000` and turn off global discovery, local discovery, relaying and NAT
   traversal. Share `~/proj/slices`.
2. **Laptop `~/.ssh/config`:** add to the `deepthinker` host entry
   ```
   LocalForward 22001 127.0.0.1:22000
   ```
   The tunnel is open whenever an `ssh deepthinker` session is open.
3. **Laptop Syncthing:** add deepthinker as a device with address `tcp://127.0.0.1:22001`.
   Turn off global discovery, local discovery, relaying and NAT traversal. Accept the
   `~/proj/slices` share into `~/slices`. If macOS asks to allow incoming connections, choose
   **Deny**: nothing needs to connect in.

Syncthing then copies each file as soon as it changes. If it ever catches `review.jsonl`
part-written, marine_count stops with an error naming the file and line; run again after the
sync finishes.
