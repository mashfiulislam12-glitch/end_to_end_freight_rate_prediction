from importlib.metadata import version

pkgs = ["fastapi", "uvicorn", "pandas", "scikit-learn",
        "huggingface_hub", "python-dotenv", "PyYAML", "dill", "catboost"]
for p in pkgs:
    print(f"{p}=={version(p)}")