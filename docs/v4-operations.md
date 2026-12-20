# V4 operations and source review

**Original V4 operations and source evidence (local/systemd design, not the installed writer).** No live ledger ships with this repository. For current V4.2 schedule-only operation see [the V4.2 guide](v4.2-setup.md). Do not activate this older writer alongside V4.2. Read the [frozen protocol](v4-protocol.md) before considering activation. V4 uses the V3 direct forecasting recipe and replaces the manual JSONL writer for this cohort. Leave the legacy CSV/JSONL files and [disabled manual template](workflows/prospective.yml) alone. Their timestamps and provenance cannot qualify them for V4.

See the [V4.1 source review](v4.1-source-review.md) and [disabled hosted option](v4.1-hosted.md). Never operate both writers.

## What was verified

A read-only source check at 2026-12-19 17:50:22.559458 UTC used [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api), with the exact request below. It created no issue or score. The raw diagnostic stayed outside Git.

~~~text
https://archive-api.open-meteo.com/v1/archive?latitude=51.5072&longitude=-0.1276&timezone=Europe%2FLondon&daily=temperature_2m_mean&models=best_match&start_date=2025-11-14&end_date=2026-12-18
raw SHA-256 5745a33af326f5e7e089f952edacc4d72d8f94dcfcc69e79d393a3dea46ce805
daily SHA-256 22d9d78da735cb9ebaf1ec3b983259be6e06c0bd619d9d8c9814fa87a4ec8dca
~~~

* The returned grid was 51.493847, −0.1630249 at 16 m, matching the [2026 source record](../data/london_temperature_2026_source.json). All 400 London dates were present. The daily 2 m temperature mean was in °C. This is the provider's aggregate, distinct from averaging daily extremes. We did not independently reconstruct hourly aggregation or verify DST weighting. A grid cell cannot represent every London neighborhood.
* At that check the previous day's value was available by approximately 17 hours 50 minutes after local day end. That is an upper bound for one day. It gives no noon delivery guarantee. There is no release timestamp in this response. Request generation time is server processing duration. Even a completed day's estimate may be preliminary.
* All 334 overlapping 2026 means matched the stored 2026 snapshot. Across 48 overlapping 2025 dates, 26 differed from the original series by 0.1 °C. Different vintages or processing could explain this. This comparison cannot isolate the cause or a revision timetable. V4 compares consecutive accepted snapshots for revisions and scores against first accepted values. best_match can change upstream models. Review changes in grid, missingness and revisions.
* The [earlier terms review](availability-report.md) records [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for data and separate non-commercial conditions for free API access. Credit Open-Meteo, identify transformations and preserve any applicable upstream credits including ECMWF and Copernicus. Current [licence](https://open-meteo.com/en/license), [terms](https://open-meteo.com/en/terms) and documentation pages returned proxy 403 here. A fresh official review of permitted use, attribution, quotas, daily aggregation, latency and revision policy remains outstanding. **Do not activate before this review and explicit approval.** Do not use a paid endpoint. No historical releases were inferred.
* Alternatives include [NOAA integrated surface observations](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) and [ECMWF ERA5](https://www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5). A London airport station would require separate station selection, hourly completeness and local-day aggregation rules. ERA5 would require its own grid, delay and revision checks. Their official pages were also blocked. Neither is an approved substitute. A change of target needs a new protocol.

## Storage and failure behavior

The production CLI accepts no observation file, issue time or override date. It obtains HTTPS responses with bounded retries for transient failures. It rejects redirects, gaps in the date axis, duplicate dates, bad units, wrong timezone, displaced grids and invalid values. Null temperatures remain explicitly missing. Only accepted cycles enter the database. A rejected fetch or aborted transaction leaves no durable forecast and no usable score. Inspect the journal for those failures.

The SQLite file contains the model, code, protocol and development fingerprints in a manifest, then a daily batch with the original response bytes, URL, UTC retrieval time, raw and normalized hashes, forecasts, exclusions and first scores. A local write lock, unique day, origin guard, rollback journal, FULL synchronous commits and hash chain protect against races and partial writes. A missed cycle is counted after the UTC window closes, starting with the first stored day. The dashboard reads a consistent transaction. Predictions are recorded internally, with no external issuance or notification.

Use a trusted local filesystem with reliable locking and fsync. Anyone with full host write access could rewrite the entire chain, forge the clock or restore an old valid database. Compare report heads with independently retained backups. A URL and hashes cannot authenticate the operator. Never point the monitor at a test database. Keep the service account, source tree, clock and original snapshots protected.

## Offline checks now

From a clean checkout with Python 3.13, install requirements-dev.txt in a virtual environment. The commands below use an empty, temporary ledger and make no weather calls.

~~~bash
export OPENBLAS_NUM_THREADS=1
python -m pytest -q
state=$(mktemp -d)
python -m thermocast.prospective init "$state/a.sqlite" > "$state/a.json"
python -m thermocast.prospective init "$state/b.sqlite" > "$state/b.json"
diff "$state/a.json" "$state/b.json"
python -m thermocast.prospective report "$state/a.sqlite"
python -m thermocast.prospective backup "$state/a.sqlite" --destination "$state/backup.sqlite"
python -m thermocast.prospective report "$state/backup.sqlite" > "$state/backup.json"
diff "$state/a.json" "$state/backup.json"
docker build -t thermocast:v4 .
docker run --rm --network none thermocast:v4 python -m thermocast.prospective init /tmp/check.sqlite
~~~

The same model recipe is fitted afresh against the frozen development split for each run. Different BLAS or dependency versions can change the fingerprint. Keep the approved environment fixed. A mismatch stops issuance. Never reset a live ledger to bypass a mismatch.

## Future activation only after approval

Use an existing always-on Linux host with systemd, NTP, Python 3.13, a trusted admin and available persistent storage. No new server, paid API, public self-hosted GitHub runner or repository write token is needed. If no suitable host exists, keep collection disabled. No unit is installed by a checkout, Docker build or CI run.

1. Complete the source review above and obtain explicit approval. Place the reviewed, pinned checkout at /opt/thermocast, owned by root and read-only to the service account. Do not auto-pull changes. Confirm the host clock, disk space, outbound HTTPS and a separate existing backup destination. Run the offline tests before initialization.
2. As an administrator on that host, provision once from the checkout. These commands assume the user and database do not exist yet.

~~~bash
cd /opt/thermocast
sudo useradd --system --home-dir /var/lib/thermocast --shell /usr/sbin/nologin thermocast
sudo install -d -m 0700 -o thermocast -g thermocast /var/lib/thermocast
sudo install -d -m 0755 /etc/thermocast
sudo python3.13 -m venv .venv
sudo .venv/bin/python -m pip install -r requirements.txt
sudo .venv/bin/python -m pip check
timedatectl show -p NTPSynchronized --value
sudo -u thermocast env OPENBLAS_NUM_THREADS=1 .venv/bin/python -m thermocast.prospective init /var/lib/thermocast/live.sqlite
sudo install -m 0644 docs/workflows/thermocast-v4.{service,timer} /etc/systemd/system/
sudo systemd-analyze verify /etc/systemd/system/thermocast-v4.{service,timer}
~~~

3. Require NTP output yes, zero cycles and a verified empty manifest. Record the head separately. Only after schedule approval, run the following. The timer has no catch-up and the service checks NTP and the approval file. The first eligible run is at 12:15 UTC.

~~~bash
sudo touch /etc/thermocast/v4-approved
sudo systemctl daemon-reload
sudo systemctl enable --now thermocast-v4.timer
systemctl list-timers thermocast-v4.timer
sudo journalctl -u thermocast-v4.service -n 50
sudo -u thermocast .venv/bin/python -m thermocast.prospective report /var/lib/thermocast/live.sqlite
~~~

4. Review logs daily and copy each verified dated backup and its head to independent protected storage. The service makes a full backup after each successful cycle. Monitor disk space and manage backup retention separately. A failed backup can follow a committed cycle. Check the report before retrying. For a manual backup use the following with an unused filename.

~~~bash
sudo -u thermocast .venv/bin/python -m thermocast.prospective backup /var/lib/thermocast/live.sqlite --destination /var/lib/thermocast/manual.sqlite
~~~

5. For private monitoring give the dashboard account read-only access to a verified backup copy outside the service directory. Set THERMOCAST_V4_DB to that absolute copy path and run `python -m streamlit run app.py --server.address=127.0.0.1`. Refresh the copy atomically after subsequent cycles. Check the displayed last retrieval time. Keep the public app disconnected.
6. Stop with `sudo systemctl disable --now thermocast-v4.timer` and allow any active service to finish. Remove the approval marker before maintenance. SQLite recovers interrupted writes on the next writable open. For a hot journal, keep all sidecars together and open the existing database with the service account's SQLite client in read-write mode before read-only reporting. For corruption, quarantine the whole directory, verify an independent backup and its externally recorded head, then restore to a clean directory with the same ownership. Never reconstruct missing issues. If committed events cannot be recovered, disclose the gap and start a separately approved cohort.
