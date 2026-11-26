# Deploying on the Raspberry Pi

After setup, the Pi runs the webapp by itself from power-on. The operator only
uses a browser: open the dashboard, sign in, press **Start**. Nobody needs SSH
or a terminal during normal use.

```text
power on -> powder-line-webapp.service starts `python -m webapp.app`
         -> operator opens http://<pi-ip>:5000, signs in, presses Start
         -> the webapp launches the station (camera -> detection -> dashboard)
```

## One-time setup (per Pi)

Run these over SSH as `cvoperator`, from `~/Documents/powder_line_vision`.

1. **Python environment.** Activate the conda env (`.venv`), then run
   `pip install -r requirements.txt`. Check that NCNN is present:
   `python -c "import ncnn"` must print nothing. Without it, Station 2
   falls back to the slow `.pt` model.
2. **Station credential.** Skip this if
   `~/.config/powder_line_vision/station.env` already exists.
   ```bash
   mkdir -p ~/.config/powder_line_vision && chmod 700 ~/.config/powder_line_vision
   (umask 077; echo "POWDER_AUTH_STATION_TOKEN=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')" \
     > ~/.config/powder_line_vision/station.env)
   ```
   For the token to load in SSH shells too, `~/.bashrc` needs this line:
   `if [ -f "$HOME/.config/powder_line_vision/station.env" ]; then set -a; . "$HOME/.config/powder_line_vision/station.env"; set +a; fi`
3. **First admin account.** Run `python -m webapp.auth_cli create-admin admin`,
   which prompts for a password of at least 12 characters.
4. **Install the service.** Run `sudo bash deploy/install_service.sh`. The
   script enables the service at boot, starts it, gives it camera access,
   opens port 5000 if `ufw` is active, and prints the dashboard address.
5. **Reboot test.** Run `sudo reboot`. Without logging in, open
   `http://<pi-ip>:5000` from another device. The sign-in page must appear.
6. **On site, in the dashboard:** go to **Calibration**, assign each
   station's camera, set the camera settings, and draw the pour zone /
   scale regions. The calibration files in this repo come from the test
   rig and won't match the client's camera position.

## First run on site, then automatic start

1. Calibrate on the **Calibration** page: assign the camera, mark the
   pour zone, save.
2. On **Live Monitoring**, press **Start** and check a few pours.
3. In `config/station2_config.yaml`, set `autostart: true`
   (`webapp/autostart.py`). Within a few seconds the station starts on
   its own if it isn't running.

From then on, Pour Sequence Verification starts by itself every time
the Pi powers on, and restarts by itself after a crash. Pressing
**Stop** keeps it stopped until **Start** is pressed or the Pi reboots.
To see what autostart is doing: `journalctl -u powder-line-webapp | grep autostart`.

## Daily use (operator)

- Open `http://<pi-ip>:5000` and sign in (a tablet or shop-floor PC
  left on the Live Monitoring page works well).
- On an NC (wrong pour order), the popup asks for a cycle reset once
  the mould is dealt with.

## Testing with a recorded video

The service already serves the dashboard, so only the station runs from
SSH. It plays at real speed, exactly like a camera, and shows on the
Station 2 card:

```bash
cd ~/Documents/powder_line_vision
python -m src.pipeline.run_pour_sequence_station --video /path/to/clip.avi \
  --calibration pour_zone.json --webapp-url http://127.0.0.1:5000 --continuous
```

Use a calibration file that matches the clip's framing.

## Admin commands (over SSH)

| Task | Command |
|---|---|
| Is it running? | `systemctl status powder-line-webapp` |
| Webapp log (live) | `journalctl -u powder-line-webapp -f` |
| A station run's log | `ls -t logs/` (newest `station2_*.log` first) |
| Restart (after a code or config change) | `sudo systemctl restart powder-line-webapp` |
| Stop / start it | `sudo systemctl stop powder-line-webapp` / `start` |
| Find the Pi's address | `hostname -I` (first address) |

While the service is running, don't also start `python -m webapp.app` by
hand: port 5000 is already taken. Stop the service first if you want to
run it manually.

**After retraining the plate detector:** run
`python scripts/export_plate_detector.py` (NCNN, imgsz 416), then restart
the service.

## Remote desktop (VNC, for maintenance)

This is a separate XFCE desktop on VNC display `:2` (port 5902). It doesn't
mirror the Pi's own GNOME screen, so it works with no monitor attached and
nobody logged in. It only accepts connections through an SSH tunnel.

**One-time setup on the Pi:**
1. Run `vncpasswd` (no sudo) to set the password. Answer `n` to "view-only
   password".
2. Run `sudo bash deploy/install_vnc.sh`.

`~/.config/tigervnc/xstartup` must force XFCE onto X11, which the file in
place does. The Pi's own desktop runs on Wayland, so without that XFCE draws
on the physical screen and the viewer stays blank. GNOME uses displays `:0`
and `:1`, so VNC has to use `:2`.

**From the laptop:**
1. Open the tunnel and keep this window open. The same command works on
   Windows (PowerShell), macOS and Linux:
   `ssh -L 5902:localhost:5902 cvoperator@<pi-ip>`
2. In TigerVNC Viewer, connect to `localhost:5902` and enter the VNC
   password.

| Problem | Fix |
|---|---|
| "Connection refused" in the viewer | The tunnel isn't open, or the service is down: `systemctl status powder-line-vnc`. |
| Grey or black screen with no panel | Check `xstartup` (see above), then `sudo systemctl restart powder-line-vnc`. The session log is `~/.config/tigervnc/*:2.log`. |
| Forgot the password | Run `vncpasswd` again. It applies to the next connection. |

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Browser can't reach the page | Use the Pi's IP, not `localhost`: over SSH, `localhost` is your own computer. Check `systemctl status powder-line-webapp`. If `ufw` is active, check `sudo ufw status` (port 5000 must be allowed). |
| Card says Idle, no video | Make sure the right station is selected and **Start** was pressed. Refresh the page and sign in again; logins last 12 h. |
| Start refused: "No camera is assigned" or "calibration" | Do step 6 for that station. |
| Camera can't be opened | The camera is unplugged, or the Calibration preview still holds it. Check `ls /dev/video*`. Reconnect the camera and press Start again. |
| `webapp_publisher.missing_station_auth_configuration` | The station was started without the token: from a shell that didn't load `~/.bashrc`, or after `station.env` was deleted. Dashboard-started stations always have it. |
| `webapp_publisher.post_failed ... Connection refused` | The webapp isn't running at the `--webapp-url` address. |
| `processing_rate.too_low` | Processing is below 8 fps, so pours may be missed. Check `ncnn` is installed and `station2_config.yaml` points at `best_ncnn_model`. |

Reference numbers (Pi 5, `20261012151005.avi`, NCNN at 416): detector
about 47 ms per frame. The full station replayed in real time reaches
about 14.4 fps (the video is 15 fps), and all 8 mould cycles come out PASS.
