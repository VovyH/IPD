from paths import RESULTS_DIR as base

for seed in (42,43,44):
    root=base/f'seed{seed}'
    log=(base/f'seed{seed}.log').read_text(errors='replace')
    vals=[s for s in log.splitlines() if s.startswith('VAL ')]
    tests=[s for s in log.splitlines() if s.startswith('TEST ')]
    errors=[s for s in log.splitlines() if s.startswith(('Traceback','ValueError:','RuntimeError:','ImportError:','PermissionError:','ModuleNotFoundError:'))]
    print(seed,len(vals),len(tests),'done' if (root/'finished.json').exists() else '', (vals+tests)[-1:] or log.splitlines()[-1][:115], errors[-2:])
