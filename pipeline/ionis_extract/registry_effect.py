"""What the registry check (registry_check.py) found, applied to the training extract.

The extract reads the published, whole-history registry. The check rebuilt it for one materialisation, without the
sealed stations and paths or anything after its time boundary, and `registry_check.compare` listed what differs.
The extract acts on two of those differences:

- **Receivers the masked registry doesn't hold** (`devices_only_published`, `devices_without_site`): known only from
  excluded spots, so in the masked registry they have no device code. The extract already drops a pair whose receiver
  has none (exclusion.extract), so these are dropped the same way, on what the masked registry would have said and
  not on a rule of their own. Their noise rows would otherwise make them listeners of "not heard" trials.
- **Stations grouped or assigned differently** (`grouped_differently`, `reassigned`): quarantined from the strict
  score (SPLITS.md §1). They still train. Their site ids are written into the extract's manifest, frozen with it, for
  the scorer to leave out.

The differences in status and locators need nothing here: no query of the extract reads either, which `reads_only_keys`
checks at every run instead of trusting. The comparison names sealed receivers, so its file stays private; nothing
this module puts in the manifest does.
"""

import hashlib
import json
import re

# station.site's evidence-dependent columns: a query that read one could carry excluded data into a trial
EVIDENCE_COLUMNS = ("status", "locator", "locators", "first_seen", "last_seen", "n_days", "n_rows", "sources")
_CODE = re.compile(r"'(?:[^'\\]|\\.)*'|--[^\n]*|/\*.*?\*/", re.S)


def reads_only_keys(*queries):
    """Refuse a query that names a registry column the excluded data could have changed (comments and strings aside)."""
    for q in queries:
        found = set(re.findall(r"\w+", _CODE.sub(" ", q))) & set(EVIDENCE_COLUMNS)
        if found:
            raise ValueError(f"a query of the extract names {sorted(found)}: the registry's value may rest on "
                             f"excluded data, so the check no longer covers it")


class RegistryEffect:
    """The check's result for one materialisation (registry_check.write_result's file), as ids of the published registry `version`.

    `sites` maps (callsign, square) to site_id and `devices` (rx_sign, rx_id, square) to device_id, both of the
    published registry, withdrawn rows left out."""

    def __init__(self, path, sha256, version, sites, devices):
        with open(path, "rb") as f:
            data = f.read()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError(f"{path} is not the registry comparison named by its checksum")
        r = json.loads(data)
        # the ids below are looked up in `version`: a result of an older registry could resolve there and still miss
        # what changed since, so the file itself must say which version it compared
        if r.get("published_version") != version:
            raise ValueError(f"the comparison is with registry version {r.get('published_version')}, not {version}")
        self.sha256, self.version = sha256, version
        self.spec_sha256, (self.first, self.last) = r["spec_sha256"], r["days"]
        if r["sites_not_published"] or r["devices_only_masked"]:
            raise ValueError("the masked registry holds sites or devices the published one lacks: the published "
                             "registry can't stand in for it")
        self.quarantined = frozenset(self._ids(sites, r["grouped_differently"] + r["reassigned"], 2, "site"))
        self.unplaced = frozenset(self._ids(devices, r["devices_only_published"] + r["devices_without_site"], 3, "device"))

    @staticmethod
    def _ids(ids, rows, n, what):
        keys = {tuple(k[:n]) for k in rows}
        missing = [k for k in keys if k not in ids]
        if missing:
            raise ValueError(f"{len(missing)} {what}s of the comparison aren't in the published registry given")
        return {ids[k] for k in keys}

    def check(self, client, sealed, split):
        """This result must be of the extract's own exclusions: its sealed set, its time boundary, and the registry
        version the trials will be built from (opportunity.sql reads the latest)."""
        if self.spec_sha256 != sealed.checksum:
            raise ValueError("the registry check was run with another sealed set")
        if self.last != str(split[1]):
            raise ValueError(f"the registry check covers evidence to {self.last}, not to the split's end {split[1]}: "
                             f"each materialisation needs its own")
        latest = client.query("SELECT (SELECT max(registry_version) FROM station.site),"
                              " (SELECT max(registry_version) FROM station.device)").result_rows[0]
        if tuple(latest) != (self.version, self.version):
            raise ValueError(f"the registry is now at version {latest}, and the check compared version {self.version}")

    def manifest(self):
        return {"comparison_sha256": self.sha256, "registry_version": self.version, "evidence_days": [self.first, self.last],
                "unplaced_receivers_dropped": len(self.unplaced), "quarantined_from_strict_score": sorted(self.quarantined)}


def from_registry(client, path, sha256, version):
    """The effect, with the ids read from the published registry."""
    p = {"v": version}
    sites = {(c, q): int(i) for c, q, i in client.query(
        "SELECT callsign, toString(square), site_id FROM station.site "
        "WHERE registry_version = {v:UInt32} AND status != 'withdrawn'", parameters=p).result_rows}
    devices = {(s, r, q): int(i) for s, r, q, i in client.query(
        "SELECT d.rx_sign, d.rx_id, toString(s.square), d.device_id FROM station.device AS d "
        "ALL INNER JOIN station.site AS s ON s.site_id = d.site_id AND s.registry_version = d.registry_version "
        "WHERE d.registry_version = {v:UInt32} AND d.status = 'active'", parameters=p).result_rows}
    return RegistryEffect(path, sha256, version, sites, devices)
