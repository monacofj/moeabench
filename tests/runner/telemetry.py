# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded, host-side Linux telemetry. No hostnames, paths or process arguments."""
import json
from pathlib import Path
import statistics
import sys
import time

def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""

def sample():
    cpu = {}
    for line in read("/proc/stat").splitlines():
        fields = line.split()
        if fields and (fields[0] == "cpu" or fields[0][3:].isdigit() and fields[0].startswith("cpu")):
            values = list(map(int, fields[1:9]))
            cpu[fields[0]] = [sum(values), values[3] + values[4]]
    freq = {}
    for path in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq"):
        value = read(path)
        if value.isdigit():
            freq[path.parent.parent.name] = int(value) / 1000
    vm = dict(line.split() for line in read("/proc/vmstat").splitlines() if len(line.split()) == 2)
    pressure = {}
    for resource in ("cpu", "memory", "io"):
        for line in read("/proc/pressure/" + resource).splitlines():
            fields = line.split()
            if fields:
                pressure[resource + "_" + fields[0]] = int(dict(x.split("=") for x in fields[1:])["total"])
    temps = []
    for directory in Path("/sys/class/hwmon").glob("hwmon*"):
        if read(directory / "name") not in ("k10temp", "coretemp", "zenpower"):
            continue
        for path in directory.glob("temp[0-9]*_input"):
            value = read(path)
            if value.lstrip("-").isdigit():
                temps.append(int(value) / 1000)
    mem = {k.rstrip(":"): int(v.split()[0])*1024 for k,v in (line.split(":",1) for line in read("/proc/meminfo").splitlines() if ":" in line) if k in ("MemTotal","MemAvailable","SwapTotal","SwapFree") and v.split() and v.split()[0].isdigit()}
    return dict(memory=mem, cpu=cpu, mhz=freq, swap={k:int(vm[k]) for k in ("pswpin","pswpout") if k in vm},
                pressure=pressure, cpu_temperature_c=max(temps) if temps else None)

def main():
    output, stop = map(Path, sys.argv[1:])
    start = time.monotonic()
    first = previous = sample()
    utilization, frequencies, temperatures = {}, {}, []
    count = 0
    available = []
    swap_used = []
    while not stop.exists():
        time.sleep(1)
        current = sample()
        count += 1
        for key, (total, idle) in current["cpu"].items():
            if key in previous["cpu"]:
                old_total, old_idle = previous["cpu"][key]
                delta = total - old_total
                if delta > 0:
                    utilization.setdefault(key, []).append(100 * (1 - (idle-old_idle)/delta))
        for key, value in current["mhz"].items():
            frequencies.setdefault(key, []).append(value)
        if current["cpu_temperature_c"] is not None:
            temperatures.append(current["cpu_temperature_c"])
        if "MemAvailable" in current["memory"]:
            available.append(current["memory"]["MemAvailable"])
        if "SwapTotal" in current["memory"] and "SwapFree" in current["memory"]:
            swap_used.append(current["memory"]["SwapTotal"]-current["memory"]["SwapFree"])
        previous = current
    def stats(values):
        return {"mean": round(statistics.mean(values), 2), "max": round(max(values), 2)}
    model = next((line.split(":",1)[1].strip() for line in read("/proc/cpuinfo").splitlines()
                  if line.startswith("model name") and ":" in line), "unavailable")
    result = dict(schema=2, memory_total_bytes=first["memory"].get("MemTotal"),
        memory_available_min_bytes=min(available) if available else None,
        swap_used_peak_bytes=max(swap_used) if swap_used else None, cpu_model=model, logical_cpus=len(first["cpu"])-1,
        governor=read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") or None,
        elapsed_seconds=round(time.monotonic()-start, 3), samples=count,
        utilization_pct={k:stats(v) for k,v in utilization.items()},
        frequency_mhz={k:stats(v) for k,v in frequencies.items()},
        temperature_c=stats(temperatures) if temperatures else None,
        swap_pages={k:previous["swap"][k]-v for k,v in first["swap"].items() if k in previous["swap"]},
        pressure_stall_us={k:previous["pressure"][k]-v for k,v in first["pressure"].items() if k in previous["pressure"]})
    output.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")

if __name__ == "__main__":
    main()
