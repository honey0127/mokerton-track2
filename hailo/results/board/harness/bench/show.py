import json, os, sys
d = os.path.expanduser(f'~/bench/{sys.argv[1]}')
r = json.load(open(f'{d}/result.json'))
keys = ('throughput_per_s', 'cold_start_s', 'peak_rss_mb', 'latency_drift_last_over_first',
        'temp_start_c', 'temp_max_c', 'cpu_khz_min', 'reported_time_over_elapsed',
        'malformed_lines', 'child_exit_code', 'needed_sigkill')
print(sys.argv[1], {k: r.get(k) for k in keys})
print('구간 p50', {k: v and v['p50'] for k, v in r['latency_ms'].items()})
print('total', r['latency_ms']['total'])
print('throttled', (r['env_after'].get('throttled') or {}).get('raw'))
print('분 처리수 p50 p99 온도 클럭')
for m in r['per_minute']:
    print(m['minute'], m['n'], m['p50'], m['p99'], m['temp_max'], m['cpu_khz_min'])
s = json.load(open(f'{d}/samples.json'))
rss = [x for x in s if x.get('rss_kb')]
if rss:
    a = next((x for x in rss if x['t'] >= 60), rss[0])
    print('RSS MB 1분/끝', round(a['rss_kb'] / 1024, 1), round(rss[-1]['rss_kb'] / 1024, 1))
print('온도 센서', sorted({k for x in s for k in (x.get('temps') or {})}))
