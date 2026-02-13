import fastf1

# Optional: enable cache (recommended)
fastf1.Cache.enable_cache("f1_cache")

def list_grand_prix_names(year):
    """
    Prints all Grand Prix names exactly as used by FastF1 for a given season.
    """
    schedule = fastf1.get_event_schedule(year)

    print(f"\nGrand Prix list for {year}:\n")
    for _, event in schedule.iterrows():
        print(
            f"Round {event['RoundNumber']:>2}: "
            f"{event['EventName']} "
            f"({event['Country']})"
        )

if __name__ == "__main__":
    list_grand_prix_names(2025)


# Grand Prix list for 2025:

# Round  0: Pre-Season Testing (Bahrain)
# Round  1: Australian Grand Prix (Australia)
# Round  2: Chinese Grand Prix (China)
# Round  3: Japanese Grand Prix (Japan)
# Round  4: Bahrain Grand Prix (Bahrain)
# Round  5: Saudi Arabian Grand Prix (Saudi Arabia)
# Round  6: Miami Grand Prix (United States)
# Round  7: Emilia Romagna Grand Prix (Italy)
# Round  8: Monaco Grand Prix (Monaco)
# Round  9: Spanish Grand Prix (Spain)
# Round 10: Canadian Grand Prix (Canada)
# Round 11: Austrian Grand Prix (Austria)
# Round 12: British Grand Prix (United Kingdom)
# Round 13: Belgian Grand Prix (Belgium)
# Round 14: Hungarian Grand Prix (Hungary)
# Round 15: Dutch Grand Prix (Netherlands)
# Round 16: Italian Grand Prix (Italy)
# Round 17: Azerbaijan Grand Prix (Azerbaijan)
# Round 18: Singapore Grand Prix (Singapore)
# Round 19: United States Grand Prix (United States)
# Round 20: Mexico City Grand Prix (Mexico)
# Round 21: São Paulo Grand Prix (Brazil)
# Round 22: Las Vegas Grand Prix (United States)
# Round 23: Qatar Grand Prix (Qatar)
# Round 24: Abu Dhabi Grand Prix (United Arab Emirates)