import argparse
import sys
import os
sys.path.append(os.getcwd())

from src.engine.trainer import train_racer
# Figure 1
from src.analysis.figure1 import generate as generate_fig1
# Figure 2
from src.analysis.figure2 import generate as generate_fig2
from src.engine.simulator import run_simulation

def main():
    parser = argparse.ArgumentParser(description="Arsenic Analysis System")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Train Command
    train_parser = subparsers.add_parser("train", help="Retrain the RACER model")
    
    # Simulate Command
    sim_parser = subparsers.add_parser("simulate", help="Run full simulation evaluation")
    
    # Visualize Command
    viz_parser = subparsers.add_parser("visualize", help="Generate figures")
    viz_parser.add_argument("--fig", type=int, choices=[1, 2], required=True, help="Figure number (1=Metrics, 2=Scalability)")

    args = parser.parse_args()
    
    if args.command == "train":
        train_racer()
        
    elif args.command == "simulate":
        run_simulation()
        
    elif args.command == "visualize":
        if args.fig == 1:
            generate_fig1()
        elif args.fig == 2:
            generate_fig2()
            
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
