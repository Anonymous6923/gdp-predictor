"""Shared constants: pilot countries and World Bank indicator definitions."""

from __future__ import annotations

# Pilot countries (variety across regions / income levels).
PILOT_COUNTRIES: list[dict[str, str | None]] = [
    {"iso3": "USA", "name": "United States", "region": "North America", "income_level": "High income"},
    {"iso3": "DEU", "name": "Germany", "region": "Europe & Central Asia", "income_level": "High income"},
    {"iso3": "MYS", "name": "Malaysia", "region": "East Asia & Pacific", "income_level": "Upper middle income"},
    {"iso3": "CHN", "name": "China", "region": "East Asia & Pacific", "income_level": "Upper middle income"},
    {"iso3": "IND", "name": "India", "region": "South Asia", "income_level": "Lower middle income"},
]

# World Bank indicator codes used across ingestion, features and the UI.
INDICATORS: list[dict[str, str | None]] = [
    {"code": "NY.GDP.MKTP.CD", "name": "GDP (current US$)", "unit": "USD"},
    {"code": "NY.GDP.PCAP.CD", "name": "GDP per capita (current US$)", "unit": "USD"},
    {"code": "NY.GDP.MKTP.KD.ZG", "name": "GDP growth (annual %)", "unit": "%"},
    {"code": "FP.CPI.TOTL.ZG", "name": "Inflation, consumer prices (annual %)", "unit": "%"},
    {"code": "SL.UEM.TOTL.ZS", "name": "Unemployment (% of total labor force)", "unit": "%"},
    {"code": "GC.DOD.TOTL.GD.ZS", "name": "Central government debt, total (% of GDP)", "unit": "%"},
    {"code": "SP.POP.TOTL", "name": "Population, total", "unit": "persons"},
]

# Convenience handles.
GDP = "NY.GDP.MKTP.CD"
GDP_PC = "NY.GDP.PCAP.CD"
GDP_GROWTH = "NY.GDP.MKTP.KD.ZG"
INFLATION = "FP.CPI.TOTL.ZG"
UNEMPLOYMENT = "SL.UEM.TOTL.ZS"
DEBT = "GC.DOD.TOTL.GD.ZS"
POPULATION = "SP.POP.TOTL"

# Sectoral value-added shares (% of GDP) — Phase 2 sectoral forecasts.
SECTOR_AGRICULTURE = "NV.AGR.TOTL.ZS"
SECTOR_INDUSTRY = "NV.IND.TOTL.ZS"
SECTOR_SERVICES = "NV.SRV.TOTL.ZS"

SECTOR_INDICATORS: list[dict[str, str | None]] = [
    {"code": SECTOR_AGRICULTURE, "name": "Agriculture, forestry, fishing value added (% of GDP)", "unit": "%"},
    {"code": SECTOR_INDUSTRY, "name": "Industry value added (% of GDP)", "unit": "%"},
    {"code": SECTOR_SERVICES, "name": "Services value added (% of GDP)", "unit": "%"},
]

# High-frequency proxy indicators for nowcasting (annual where available).
HF_INDICATORS: list[dict[str, str | None]] = [
    {"code": "EG.ELC.RNEW.ZS", "name": "Renewable electricity output (% of total)", "unit": "%"},
    {"code": "IT.NET.USER.ZS", "name": "Individuals using the Internet (% of population)", "unit": "%"},
    {"code": "SP.DYN.LE00.IN", "name": "Life expectancy at birth (years)", "unit": "years"},
]