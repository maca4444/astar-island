import requests
 

def query_sim():
    result = session.post(f"{BASE}/astar-island/simulate", json={
    "round_id": round_id,
    "seed_index": 0,
    "viewport_x": 10,
    "viewport_y": 5,
    "viewport_w": 15,
    "viewport_h": 15,
    }).json()
    
    grid = result["grid"]                # 15x15 terrain after simulation
    settlements = result["settlements"]  # settlements in viewport with full stats
    viewport = result["viewport"]        # {x, y, w, h}



def main():
    BASE = "https://api.ainm.no"
 
    # Option 1: Cookie-based auth
    session = requests.Session()
    session.cookies.set("access_token", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiI5ODVkMGU4Yi0xYWJjLTQ1M2UtYmY2ZC03NTYwMjEwMGU1YTkiLCJlbWFpbCI6Im1pYW5vcnZvbGxAZ21haWwuY29tIiwiaXNfYWRtaW4iOmZhbHNlLCJleHAiOjE3NzQ1NDkzMzl9.fcXN15CXTWVuaH_2wUJbFqknXKuCMzVk3yUeGcymvI0")
    

    rounds = session.get(f"{BASE}/astar-island/rounds").json()
    active = next((r for r in rounds if r["status"] == "active"), None)
    
    if active:
        round_id = active["id"]
        print(f"Active round: {active['round_number']}")


    detail = session.get(f"{BASE}/astar-island/rounds/{round_id}").json()
    
    width = detail["map_width"]      # 40
    height = detail["map_height"]    # 40
    seeds = detail["seeds_count"]    # 5
    print(f"Round: {width}x{height}, {seeds} seeds")
    
    for i, state in enumerate(detail["initial_states"]):
        grid = state["grid"]           # height x width terrain codes
        settlements = state["settlements"]  # [{x, y, has_port, alive}, ...]
        print(f"Seed {i}: {len(settlements)} settlements")



if __name__ == "__main__":
    main()
