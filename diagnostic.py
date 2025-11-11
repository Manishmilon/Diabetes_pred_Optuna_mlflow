import sys
import os
import inspect

# Add project root to PYTHONPATH
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, ROOT)

# Import load_data module
try:
    import src.data.load_data as m
except Exception as e:
    print("ERROR importing load_data:", e)
    sys.exit()

# Show where the file is loaded from
print("Loaded from:", m.__file__)

# List available functions in module
print("\nFunctions found in load_data:")
print([f for f in dir(m) if callable(getattr(m, f))])

# Print source code of load_data.py (optional but useful)
print("\nFull file content:\n")
print(inspect.getsource(m))
