# Sending Station 2's OK/NC result to the client's PLC

Station 2 can send its OK/NC result to the client's PLC over Ethernet,
using **Modbus TCP**. The PLC then controls the machine from it, for
example by blocking the press on NC. It is **off by default**. Nothing
reaches the PLC until you enable it in `config/station2_config.yaml`.

```text
camera -> Station 2 (Pi) -> decides OK / NC
                         -> Ethernet cable -> PLC holding registers
                                           -> PLC program controls the machine
```

The Pi is the Modbus **client**: every 0.2 s it writes three numbers into
the PLC's memory. The PLC is the Modbus **server** and only has to accept
those writes. Code: `src/utils/plc_modbus_output.py`.

> This is a **quality interlock**, not a safety device. Personnel safety
> must stay on the client's own safety-rated circuits (e-stops, guards,
> light curtains).

## 1. What the PLC receives

Three consecutive **holding registers**, starting at
`plc_modbus_start_register` (default `0`):

| Register | Name | Values |
|---|---|---|
| start + 0 | **status** | `0` = undecided (mould in progress, or NC just reset) · `1` = **OK** · `2` = **NC** |
| start + 1 | **heartbeat** | Goes up by 1 on every processed camera frame (about 9 per second). Wraps 65535 → 0. |
| start + 2 | **cycle** | Current mould cycle number. Wraps 65535 → 0. |

Behaviour of `status` over one mould:

```text
blue poured ........ 0 (undecided)
red poured ......... 1 (OK)    -> next pour starts a new cycle -> 0
red first / red late 2 (NC)    -> stays 2 until the operator presses
                                  "Reset cycle" in the webapp -> 0
```

A new pour never clears an NC. Only the operator's reset does.

### The heartbeat is mandatory for the PLC

If the Pi crashes, the program stops, the camera fails, the cable is
pulled or the Pi loses power, **`status` keeps its last value**, which
may be `1` (OK). The heartbeat is the only way the PLC can tell that
the vision system has stopped.

**The PLC must treat "heartbeat unchanged for 2 seconds" as NC.**

## 2. Questions to settle with the client first

Send these to the client's PLC programmer before going on site:

1. PLC make and model.
2. Does it support **Modbus TCP server** (also called "slave")? Is it
   built in, or does it need a licence, module or function block? (For
   example, a Siemens S7-1200/1500 needs an `MB_SERVER` block in its program.)
3. Which Ethernet port can the Pi use: a free port on the PLC, or a port
   on the machine network switch?
4. The **IP address of the PLC**, and a free IP address for the Pi on the
   same network (with the subnet mask, e.g. `255.255.255.0`).
5. Modbus **unit ID** (often `1`, sometimes ignored by the PLC) and port
   (normally `502`).
6. Which **holding register addresses** they want the Pi to write (three
   in a row). Note their numbering: many manuals say `40001` for what is
   address `0` on the wire. Agree on this explicitly. See section 6.
7. What the machine should do on **NC** (block the press, alarm, stop
   the line) and on **undecided** (`0`).
8. Whether site IT/OT must approve a new device on the machine network.
9. The station handoff decision in section 3.

If their PLC cannot act as a Modbus TCP server (it can only read from
other devices), tell the developer: the Pi would need a server mode,
which is not built yet.

## 3. Decision needed: Continuous mode vs handoff

In normal production, the webapp runs the stations in **handoff** mode:
after a PASS, Station 2 stops itself and starts Station 1. While Station
2 is stopped, the **heartbeat stops too**, so a PLC watchdog would
raise a fault between every pour.

Choose one, together with the client:

- **A. Run Station 2 in Continuous mode** (tick **Continuous** before
  pressing Start). The heartbeat never stops while the station is
  running. This is the simplest option for the PLC.
- **B. Keep handoff.** The PLC only checks the heartbeat while a pour is
  expected (for example, between "mould in position" and "press down").
  This needs extra logic in their PLC program.

## 4. Pi setup

### 4.1 Network cable and IP address

Connect the Pi's Ethernet port to the PLC (or the machine network
switch). The Pi keeps using Wi-Fi for the dashboard; the cable is only
for the PLC.

Give the Pi's Ethernet port a fixed address on the PLC network. Replace
the example addresses with the ones from question 4:

```bash
sudo nmcli con add type ethernet ifname eth0 con-name plc-link \
  ipv4.method manual ipv4.addresses 192.168.0.50/24 ipv4.never-default yes
sudo nmcli con up plc-link
```

- `192.168.0.50/24` is the Pi's address and subnet (`/24` = `255.255.255.0`).
- `ipv4.never-default yes` stops the Pi sending internet traffic through
  the PLC network, so Wi-Fi keeps working as before.
- Don't set a gateway unless the client asks for one.

Check that the PLC answers (replace with the PLC's IP):

```bash
ping -c 3 192.168.0.10
nc -zv 192.168.0.10 502      # "succeeded" = Modbus port is open
```

If `ping` works but `nc` fails, Modbus TCP server isn't enabled on the
PLC, or a firewall is in the way. That has to be fixed on the client's side.

### 4.2 Python package

`pymodbus` is in `requirements.txt`. On a new Pi it is installed by the
normal `pip install -r requirements.txt`. Check:

```bash
python -c "import pymodbus; print(pymodbus.__version__)"   # 3.8.6
```

### 4.3 Enable the output

Edit the **PLC output** section at the bottom of
`config/station2_config.yaml`:

```yaml
plc_output_enabled: true
plc_modbus_host: 192.168.0.10        # the PLC's IP address
plc_modbus_port: 502
plc_modbus_unit_id: 1
plc_modbus_start_register: 0         # first of the three registers, 0-based
plc_modbus_write_interval_seconds: 0.2
plc_modbus_timeout_seconds: 1.0
```

Then **Stop** and **Start** Station 2 in the dashboard. The setting is
read when the station starts.

To disable it again, set `plc_output_enabled: false` and restart the
station.

## 5. What the PLC programmer needs to build

1. **Enable Modbus TCP server** on the PLC, on port 502, with the three
   agreed holding registers writable.
2. **Heartbeat watchdog:** remember the last heartbeat value; if it
   hasn't changed for 2 s, set an internal "vision fault" flag.
3. **Machine logic**, for example:

   ```text
   vision_ok  = (status == 1) AND NOT vision_fault
   vision_nc  = (status == 2) OR vision_fault
   allow press only when vision_ok
   ```

   What `status == 0` (undecided) does is the client's choice
   (question 7).
4. Optional: show `status` and `cycle` on the HMI, to help with fault finding.

## 6. Register numbering

The config value is the address **as sent on the wire, starting at 0**.
PLC manuals and HMI software often show addresses differently:

| PLC manual / software shows | Set `plc_modbus_start_register` to |
|---|---|
| `40001` (Modicon style) | `0` |
| `40101` | `100` |
| `%MW0` / `D0` / `HR0`, "address 0" | `0` |
| `%MW100` / `D100` | `100` (check the PLC's Modbus mapping table) |

If the values show up **one register off** on the PLC (status shows
up in the heartbeat's place), the numbering is 1-based on their side.
Change `plc_modbus_start_register` by 1 and restart the station.

## 7. Commissioning test on site

Do this with the client's PLC programmer watching the registers live in
their PLC software.

1. **Start Station 2** (Continuous ticked, if decision A).
   - Their software: **heartbeat** keeps counting, **status** = `0`.
   - Station log: `plc_modbus_output.started`, with no
     `plc_modbus_output.write_failed` after it.
2. **Correct pour** (blue, then red) → status becomes `1`.
3. **Next pour** → status goes back to `0`, **cycle** goes up by 1.
4. **Wrong pour** (red first) → status `2`. Pour again → still `2`.
5. **Reset cycle** in the webapp popup → status `0`.
6. **Stop Station 2** → heartbeat stops counting; within 2 s the PLC
   shows its vision fault.
7. **Pull the Ethernet cable** while running → PLC shows vision fault.
   Plug it back in → heartbeat resumes by itself within a few seconds;
   the log shows `plc_modbus_output.recovered`.
8. Confirm the machine reacts as agreed to OK, NC, undecided and vision
   fault.

Keep a note of the final IP addresses, register addresses and the handoff
decision for the client's documentation.

### Optional: bench test without the real PLC

To test on the Pi itself before going on site, run a fake PLC in one
terminal:

```bash
python - <<'EOF'
from pymodbus.server import StartTcpServer
from pymodbus.datastore import ModbusSequentialDataBlock, ModbusSlaveContext, ModbusServerContext
print("fake PLC listening on 127.0.0.1:5020")
StartTcpServer(context=ModbusServerContext(slaves=ModbusSlaveContext(
    hr=ModbusSequentialDataBlock(0, [0] * 10)), single=True), address=("127.0.0.1", 5020))
EOF
```

Set `plc_modbus_host: 127.0.0.1` and `plc_modbus_port: 5020` in the
config, start Station 2 (a recorded video works, see `DEPLOYMENT.md`),
and read the registers in a second terminal:

```bash
python -c "
from pymodbus.client import ModbusTcpClient
c = ModbusTcpClient('127.0.0.1', port=5020); c.connect()
print(c.read_holding_registers(0, count=3).registers)   # [status, heartbeat, cycle]
"
```

Put the real PLC address back in the config afterwards.

## 8. Troubleshooting

Station logs are in `logs/station2_<timestamp>.log`. The dashboard also
shows the end of the log.

| Symptom | Cause / fix |
|---|---|
| No `plc_modbus_output.started` in the log | `plc_output_enabled` is still `false`, or the station wasn't restarted after editing the config. |
| Station won't start: `plc_output_enabled is true but plc_modbus_host is not set` | Fill in `plc_modbus_host`. |
| `write_failed ... connect failed` | Wrong PLC IP, cable unplugged, Pi's `eth0` not on the PLC subnet, or Modbus server not enabled on the PLC. Re-run the `ping` / `nc` checks in 4.1. |
| `write_failed ... PLC rejected the write` | Wrong register addresses (outside the PLC's allowed range), registers not writable, or wrong unit ID. Check with the PLC programmer. |
| Values appear in the wrong registers | 0-based vs 1-based numbering. See section 6. |
| PLC shows a vision fault between every pour | Station 2 is in handoff mode. See section 3. |
| Dashboard / Wi-Fi stopped working after setting up `eth0` | `ipv4.never-default yes` is missing. Run `sudo nmcli con mod plc-link ipv4.never-default yes && sudo nmcli con up plc-link`. |

A PLC that is unreachable never slows down or stops the vision station.
Failures are logged once when they start and once when they clear, and
the Pi keeps reconnecting by itself.
