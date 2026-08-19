import json, sys, time

def run_tests(agent_code, tasks):
    results = []
    env = {"__name__": "__main__"}
    try:
        exec(compile(agent_code, "<agent>", "exec"), env)
    except Exception as e:
        return [{"id": t["id"], "passed": False, "error": str(e), "elapsed_ms": 0} for t in tasks]
    
    for task in tasks:
        t0 = time.time()
        try:
            # Set up the function/class stub
            setup_env = dict(env)
            exec(compile(task["setup"], "<setup>", "exec"), setup_env)
            
            # Copy agent methods into the test environment
            for name, obj in list(env.items()):
                if not name.startswith("_"):
                    setup_env[name] = obj
            
            # Run the test
            exec(compile(task["test"], "<test>", "exec"), setup_env)
            elapsed = (time.time() - t0) * 1000
            results.append({"id": task["id"], "passed": True, "error": "", "elapsed_ms": elapsed})
        except Exception as e:
            elapsed = (time.time() - t0) * 1000
            results.append({"id": task["id"], "passed": False, "error": str(e), "elapsed_ms": elapsed})
    
    return results

if __name__ == "__main__":
    agent_code = sys.stdin.read()
    tasks = json.loads(open("/eval/tasks.json").read())
    results = run_tests(agent_code, tasks)
    print(json.dumps(results))
