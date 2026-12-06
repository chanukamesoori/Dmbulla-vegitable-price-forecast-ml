"""Check spatial and lead coverage of a single public archived run; no fitting."""
import json
from urllib.parse import urlencode
from urllib.request import urlopen
import pandas as pd
from .data import ROOT,load_sources

def main():
    _,weather,_=load_sources()
    sites=weather.drop_duplicates("district").sort_values("district")
    params={"latitude":",".join(sites.latitude.astype(str)),
            "longitude":",".join(sites.longitude.astype(str)),
            "models":"ecmwf_ifs","run":"2025-01-01T00:00","timezone":"GMT",
            "hourly":"temperature_2m,precipitation","forecast_days":9}
    url="https://single-runs-api.open-meteo.com/v1/forecast?"+urlencode(params)
    with urlopen(url,timeout=30) as response:
        payload=json.load(response)
    counts={}
    for district,location in zip(sites.district,payload,strict=True):
        hours=pd.DataFrame(location["hourly"]).set_index("time")
        hours.index=pd.to_datetime(hours.index,utc=True).tz_convert("Asia/Colombo")
        period=hours.loc["2025-01-02":"2025-01-08"]
        coverage=period.groupby(period.index.date).count()
        assert coverage.shape==(7,2) and (coverage==24).all().all()
        counts[district]=len(period)
    print(json.dumps({"url":url,"complete_hourly_pairs_by_district":counts},indent=2))

if __name__=="__main__":
    main()
