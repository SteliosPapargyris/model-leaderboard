"""Model fetchers. base.py is the shared contract (scaffold); one module per producer route:
ecmwf.py, noaa.py, dwd.py, eccc.py, cira.py (fetcher modules), each with make_fetcher(model_id, **kwargs)."""
