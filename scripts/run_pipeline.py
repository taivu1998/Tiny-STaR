import subprocess
import sys
import yaml
import argparse

def run_step(cmd):
    print(f"\n🚀 Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    
    with open(args.config) as f:
        config = yaml.safe_load(f)
        
    print("=== STARTING STaR FLYWHEEL ===")
    
    for i in range(config['project']['num_iterations']):
        print(f"\n >>> ITERATION {i} <<<")
        
        # 1. Standard Generation
        run_step([sys.executable, "scripts/generate.py", "--config", args.config, "--iter", str(i), "--mode", "standard"])
        
        # 2. Filter (Extracts Valid and Incorrect)
        run_step([sys.executable, "scripts/filter.py", "--config", args.config, "--iter", str(i)])
        
        # 3. Rationalization (Fixes Incorrect)
        if config['generation']['rationalization']:
            print("💡 Running Rationalization...")
            run_step([sys.executable, "scripts/generate.py", "--config", args.config, "--iter", str(i), "--mode", "rationalize"])
            # Re-run filter to merge fixed traces into buffer
            run_step([sys.executable, "scripts/filter.py", "--config", args.config, "--iter", str(i)])
            
        # 4. Train (on Cumulative Buffer)
        run_step([sys.executable, "scripts/train.py", "--config", args.config, "--iter", str(i)])
        
    print("\n✅ Loop Complete.")

if __name__ == "__main__":
    main()