"""Hourly collection entry point; no live fetching until licensed adapters exist."""
from app.providers.sportradar import SportradarClient
from app.providers.api_football import ApiFootballClient

def main():
    for item in (SportradarClient().status(), ApiFootballClient().status()):
        print(f"{item.name}: configured={item.configured}; {item.note}")
    print("Collection not executed: provider adapters are not implemented.")

if __name__ == "__main__":
    main()
