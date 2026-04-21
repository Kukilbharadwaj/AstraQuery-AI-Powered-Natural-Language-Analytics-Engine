"""
Root application entrypoint for Hugging Face Spaces deployment.
This securely bridges the execution into the core app/app.py without modifying it.
"""
import sys
import os

# Ensure the root directory is added to Python's system path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Execute the inner Streamlit application natively
import app.app
