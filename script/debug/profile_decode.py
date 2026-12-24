"""Short MTP graph profile. Never use profiling latencies as benchmark data."""

import requests
from probe_api import URL
from probe_mtp import run

requests.post(URL + "/start_profile", timeout=300).raise_for_status()
try:
    run(8)
finally:
    requests.post(URL + "/stop_profile", timeout=1200).raise_for_status()
