# Connecting to PCSS Eagle

The login address is **`ssh.hpc.pcss.pl`**. It replaced `eagle.man.poznan.pl`
in December 2026, and PCSS removed the SSH keys from all accounts at the same
time, so everyone has to register a public key again.

## 1. Create a key

In PowerShell:

```powershell
ssh-keygen -t ed25519 -f "$HOME\.ssh\id_ed25519_pcss"
```

On Linux, macOS or WSL:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_pcss
```

PCSS asks for an ed25519 key. Set a passphrase when asked. The file without
`.pub` is the private key: keep it on your computer, and never upload it to the
cluster, commit it or send it to anyone.

## 2. Register the public key

1. Log in at <https://pcss.plcloud.pl/>.
2. Click the icon in the top-right corner, then **Edit profile**.
3. Paste the whole content of `id_ed25519_pcss.pub` into **SSH public key**.
4. Click **Save**.

See the [PCSS guide](https://help.pcss.plcloud.pl/portal/portal/ssh/) for
PuTTY.

## 3. Add a host entry

Add this to `~/.ssh/config` (on Windows `C:\Users\<you>\.ssh\config`):

```
Host eagle
    HostName ssh.hpc.pcss.pl
    User <username>
    IdentityFile ~/.ssh/id_ed25519_pcss
    IdentitiesOnly yes
    ServerAliveInterval 60
```

`<username>` is your cluster login, for example `jan-kowalski`.

## 4. Connect

```bash
ssh eagle
```

The first connection shows the server's fingerprint and asks whether to trust
it. The new server has a different fingerprint from the old one. PCSS does not
publish it, so ask support-hpc@man.poznan.pl if you want to confirm it.

### Enter the passphrase only once

`ssh-agent` keeps the unlocked key in memory, which scripts and other
non-interactive tools need.

On Windows, enable the agent once in PowerShell started **as administrator**:

```powershell
Set-Service ssh-agent -StartupType Automatic
Start-Service ssh-agent
```

Then load the key in a normal PowerShell window:

```powershell
ssh-add "$HOME\.ssh\id_ed25519_pcss"
```

Only Windows' own `ssh.exe` (the one PowerShell uses) can reach this agent. Git
Bash and WSL use a different `ssh`.

On Linux, macOS, WSL or Git Bash, run this in the shell you connect from:

```bash
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519_pcss
```

## Using the helper script

[`scripts/connect_to_cluster.sh`](../../scripts/connect_to_cluster.sh) connects
with the settings from your env file instead of `~/.ssh/config`:

```bash
bash scripts/connect_to_cluster.sh
```

It reads `.env.test`, or `.env` if there is no `.env.test` (see
[`.env.example`](../../.env.example) for the format):

| Variable          | Meaning                                                                    |
| ----------------- | -------------------------------------------------------------------------- |
| `USERNAME`        | Your cluster login.                                                        |
| `CLUSTER_ADDRESS` | The login address, `ssh.hpc.pcss.pl`.                                      |
| `SSH_KEY`         | Optional private key contents. Without it, `ssh` uses `ssh-agent` and your default keys. |
| `CLUSTER_IP`      | Optional IP address, used only when `CLUSTER_ADDRESS` does not resolve.    |

If `SSH_KEY` is set, the script writes it to a temporary `0600` file and removes
that file on exit. Prefer `ssh-agent`, above all if your checkout is in a
synced folder such as OneDrive.

## Troubleshooting

| Symptom | Cause and fix |
| ------- | ------------- |
| `Could not resolve hostname ssh.hpc.pcss.pl` | Your network's name server does not know the new address. This happened on the PUT network in December 2026. See below. |
| Connection to `eagle.man.poznan.pl` times out | Old address. Use `ssh.hpc.pcss.pl`. |
| `Permission denied (publickey)` | The public key is not registered in the PCSS portal, or `ssh` uses a different key or cannot unlock it. `ssh -v eagle` shows which key it offers. |
| Login succeeds but the prompt takes 20–30 seconds | The login host is busy. Wait. |

When the name does not resolve, look up the current IP address on another
network with `nslookup ssh.hpc.pcss.pl` (it was `150.254.160.199` on 15 December
2026). Then set `CLUSTER_IP` in the env file for the helper script, or pass it
to `ssh`:

```bash
ssh -o HostName=<ip> -o HostKeyAlias=ssh.hpc.pcss.pl eagle
```

`HostKeyAlias` makes `ssh` check the server against the fingerprint you already
trust for `ssh.hpc.pcss.pl`.
