"""
Master Execution Script for ML Lab Experiments (01 to 20)
Executes each experiment python script, records the exact terminal output, and generates OUTPUT.md inside each experiment directory.
"""

import os
import subprocess
import sys

def run_experiment(exp_num):
    exp_dir = f"Experiment-{exp_num:02d}"
    script_name = f"experiment_{exp_num:02d}.py"
    
    abs_exp_dir = os.path.abspath(exp_dir)
    script_path = os.path.join(abs_exp_dir, script_name)
    output_md_path = os.path.join(abs_exp_dir, "OUTPUT.md")
    
    if not os.path.exists(script_path):
        print(f"[-] Script not found: {script_path}")
        return False

    print(f"\n[{exp_num:02d}/20] Running {exp_dir}/{script_name}...")

    try:
        res = subprocess.run(
            [sys.executable, script_name],
            cwd=abs_exp_dir,
            capture_output=True,
            text=True,
            check=True
        )
        stdout_output = res.stdout.strip()
        stderr_output = res.stderr.strip()
        
        md_content = f"""# Execution Output - Experiment {exp_num:02d}

## Environment & Run Details
- **Script Executed**: '{script_name}'
- **Working Directory**: '{exp_dir}'
- **Python Version**: '{sys.version.split()[0]}'

## Terminal Output ('stdout')
'''text
{stdout_output}
'''
"""
        if stderr_output:
            md_content += f"""
## Error Logs ('stderr')
'''text
{stderr_output}
'''
"""

        with open(output_md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

        print(f"[+] Successfully executed Experiment {exp_num:02d} and generated OUTPUT.md")
        return True

    except subprocess.CalledProcessError as e:
        print(f"[!] Failed Experiment {exp_num:02d} with exit code {e.returncode}")
        print(f"Error output:\n{e.stderr}")
        
        md_content = f"""# Execution Output - Experiment {exp_num:02d} (FAILED)

## Terminal Output ('stdout')
'''text
{e.stdout.strip()}
'''

## Error Output ('stderr')
'''text
{e.stderr.strip()}
'''
"""
        with open(output_md_path, "w", encoding="utf-8") as f:
            f.write(md_content)
        return False

def main():
    print("="*70)
    print("AUTOMATED EXECUTION RUNNER FOR ALL 20 ML LAB EXPERIMENTS")
    print("="*70)
    
    results = {}
    for i in range(1, 21):
        success = run_experiment(i)
        results[i] = success

    print("\n" + "="*70)
    print("SUMMARY OF ALL EXPERIMENT RUNS")
    print("="*70)
    passed = sum(1 for v in results.values() if v)
    for i in range(1, 21):
        status = "PASSED [OK]" if results[i] else "FAILED [X]"
        print(f"Experiment-{i:02d}: {status}")

    print(f"\nTotal: {passed}/20 Experiments Executed Successfully!")

if __name__ == "__main__":
    main()
