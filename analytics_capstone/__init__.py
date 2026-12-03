try:
    from analytics_capstone import config  # noqa: F401
except ImportError:  # optional tooling deps (loguru, python-dotenv) not installed
    # config only sets up logging and path constants. The modeling and pipeline modules
    # depend on neither, so the package stays importable without the extra packages.
    pass
