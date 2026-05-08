# probe_preproc_args.py
import inspect
from patato import DefaultMSOTPreProcessor, PreProcessor, MSOTPreProcessor

for cls in [DefaultMSOTPreProcessor, MSOTPreProcessor, PreProcessor]:
    print(f"\n=== {cls.__name__} ===")
    try:
        print("Signature:", inspect.signature(cls.__init__))
    except (ValueError, TypeError) as e:
        print(f"  signature unavailable: {e}")
    if cls.__init__.__doc__:
        print("Docstring:")
        print(cls.__init__.__doc__)
    print("Source location:")
    try:
        print(f"  {inspect.getsourcefile(cls)}:{inspect.getsourcelines(cls)[1]}")
    except Exception:
        pass

# Also try instantiating with no args to see defaults
print("\n=== Try DefaultMSOTPreProcessor() with no args ===")
try:
    p = DefaultMSOTPreProcessor()
    print("OK. Attributes after init:")
    for attr in dir(p):
        if not attr.startswith("_") and not callable(getattr(p, attr, None)):
            try:
                print(f"  {attr} = {getattr(p, attr)}")
            except Exception:
                pass
except Exception as e:
    print(f"Failed: {e}")