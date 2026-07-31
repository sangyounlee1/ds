"""Allow running as: python -m switch_seg_pipeline"""
import sys
import os

# Ensure parent directory is in path for relative imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from switch_seg_pipeline.pipeline import main

if __name__ == "__main__":
    main()
