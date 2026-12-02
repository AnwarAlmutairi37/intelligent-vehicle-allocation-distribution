import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


st.set_page_config(page_title="Smart Fleet Dispatch IDSS", layout="wide")

FIXED_COST = 50
FUEL_PRICE = 1.79
BOTTLE_WEIGHT = 10
UNLOADING_SECONDS = 10
MAX_ROUTE_MINUTES = 540
DEPARTURE_MINUTES = 8 * 60

TRUCKS = {
    "Large": {"capacity": 6000, "efficiency": 5.5},
    "Medium": {"capacity": 4000, "efficiency": 5.0},
    "Small 1": {"capacity": 3000, "efficiency": 4.5},
    "Small 2": {"capacity": 3000, "efficiency": 4.5},
}


@st.cache_data
def load_files(dataset_file, matrix_file):
    dataset = pd.read_excel(dataset_file)
    matrix = pd.read_csv(matrix_file, index_col=0)
    matrix.index = matrix.index.astype(str)
    matrix.columns = matrix.columns.astype(str)
    matrix = matrix.astype(float)

    distances = (
        dataset[["Origin", "Destination", "Distance_m"]]
        .drop_duplicates(["Origin", "Destination"])
        .set_index(["Origin", "Destination"])["Distance_m"]
        .to_dict()
    )
    distances = {(i, j): value / 1000 for (i, j), value in distances.items()}
    return matrix, distances


@st.cache_data
def evaluate_travel_time_model(dataset_file):
    dataset = pd.read_excel(dataset_file)
    features = [
        "Origin", "Destination", "Distance_m", "Traffic_Demand",
        "Weather", "Departure_Period",
    ]
    target = "Travel_Time_s"
    if not all(column in dataset.columns for column in features + [target]):
        return None

    X_train, X_test, y_train, y_test = train_test_split(
        dataset[features], dataset[target] / 60, test_size=0.20, random_state=42
    )
    categorical = [
        "Origin", "Destination", "Traffic_Demand",
        "Weather", "Departure_Period",
    ]
    preprocessor = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numeric", "passthrough", ["Distance_m"]),
    ])
    model = Pipeline([
        ("preprocessing", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=200, max_depth=15, min_samples_split=5,
            min_samples_leaf=2, max_features=1.0, bootstrap=True,
            max_samples=0.8, random_state=42, n_jobs=-1,
        )),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return {
        "r2": r2_score(y_test, predictions),
        "mse": mean_squared_error(y_test, predictions),
        "mae": np.mean(np.abs(y_test.to_numpy() - predictions)),
    }


def create_routes(customers, demand, matrix, distances, unloading_seconds=UNLOADING_SECONDS):
    routes = []
    for size in range(1, len(customers) + 1):
        for subset in itertools.combinations(customers, size):
            for order in itertools.permutations(subset):
                sequence = ("Depot",) + order + ("Depot",)
                travel_seconds = sum(
                    matrix.loc[sequence[i], sequence[i + 1]]
                    for i in range(len(sequence) - 1)
                )
                bottles = sum(demand[customer] for customer in order)
                unloading_minutes = bottles * unloading_seconds / 60
                delivery_travel_seconds = sum(
                    matrix.loc[sequence[i], sequence[i + 1]]
                    for i in range(len(sequence) - 2)
                )
                delivery_time = delivery_travel_seconds / 60 + unloading_minutes
                return_time = travel_seconds / 60 + unloading_minutes
                distance = sum(
                    distances[(sequence[i], sequence[i + 1])]
                    for i in range(len(sequence) - 1)
                )
                if return_time <= MAX_ROUTE_MINUTES:
                    routes.append({
                        "sequence": sequence,
                        "customers": order,
                        "bottles": bottles,
                        "delivery_time": delivery_time,
                        "return_time": return_time,
                        "travel": delivery_travel_seconds / 60,
                        "distance": distance,
                    })
    return routes


def clock_time(minutes_after_departure):
    total_minutes = int(round(DEPARTURE_MINUTES + minutes_after_departure))
    hour = (total_minutes // 60) % 24
    minute = total_minutes % 60
    suffix = "AM" if hour < 12 else "PM"
    display_hour = hour % 12 or 12
    return f"{display_hour}:{minute:02d} {suffix}"


def solve(routes, customers, demand, cost_weight, time_weight, mode="weighted", fleet=None):
    fleet = fleet or TRUCKS
    variables = []
    for truck_name, truck in fleet.items():
        for route in routes:
            if route["bottles"] * BOTTLE_WEIGHT <= truck["capacity"]:
                variables.append((truck_name, route))

    n = len(variables)
    costs = np.array([
        FIXED_COST + route["distance"] / fleet[name]["efficiency"] * FUEL_PRICE
        for name, route in variables
    ])
    times = np.array([route["delivery_time"] for _, route in variables])

    if mode == "cost":
        objective = costs
    elif mode == "time":
        objective = times
    else:
        objective = cost_weight * costs / max(costs) + time_weight * times / max(times)

    row_count = len(customers) + len(fleet)
    matrix = lil_matrix((row_count, n), dtype=float)
    lower = np.full(row_count, -np.inf)
    upper = np.full(row_count, np.inf)

    for row, customer in enumerate(customers):
        for col, (_, route) in enumerate(variables):
            if customer in route["customers"]:
                matrix[row, col] = 1
        lower[row] = 1
        upper[row] = 1

    for truck_row, truck_name in enumerate(fleet, start=len(customers)):
        for col, (name, _) in enumerate(variables):
            if name == truck_name:
                matrix[truck_row, col] = 1
        upper[truck_row] = 1

    result = milp(
        c=objective,
        integrality=np.ones(n),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=LinearConstraint(matrix.tocsr(), lower, upper),
        options={"time_limit": 120},
    )

    if not result.success:
        return None

    selected = [
        variables[i]
        for i, value in enumerate(result.x)
        if value > 0.5
    ]

    rows = []
    total_cost = 0
    makespan = 0

    for name, route in selected:
        truck = fleet[name]
        fuel_cost = route["distance"] / truck["efficiency"] * FUEL_PRICE
        route_cost = FIXED_COST + fuel_cost
        total_cost += route_cost
        makespan = max(makespan, route["delivery_time"])
        truck_icon = {"Large": "🚛", "Medium": "🚚", "Small 1": "🚐", "Small 2": "🚐"}.get(name, "🚚")
        rows.append({
            "Truck": f"{truck_icon} {name}",
            "Route": " -> ".join(route["sequence"]),
            "Bottles": route["bottles"],
            "Load (kg)": route["bottles"] * BOTTLE_WEIGHT,
            "Capacity (kg)": truck["capacity"],
            "Utilization (%)": round(route["bottles"] * BOTTLE_WEIGHT / truck["capacity"] * 100, 1),
            "Delivery Time (min)": round(route["delivery_time"], 2),
            "Delivery Completion": clock_time(route["delivery_time"]),
            "Return Time (min)": round(route["return_time"], 2),
            "Cost (SAR)": round(route_cost, 2),
        })

    result_table = pd.DataFrame(rows)
    if not result_table.empty:
        result_table = result_table[
            [
                "Truck",
                "Route",
                "Bottles",
                "Load (kg)",
                "Capacity (kg)",
                "Utilization (%)",
                "Delivery Time (min)",
                "Delivery Completion",
                "Return Time (min)",
                "Cost (SAR)",
            ]
        ]
    return result_table, total_cost, makespan


def explanation_text(table, total_cost, makespan, demand, cost_percent):
    used_trucks = len(table)
    total_bottles = sum(demand.values())
    return (
        f"The model selected {used_trucks} truck(s) to deliver {total_bottles} bottles "
        f"across {len(demand)} customer stations. The transportation cost is "
        f"{total_cost:.2f} SAR and the latest Delivery Time is {makespan:.2f} minutes. "
        f"The current priorities are {cost_percent}% cost and {100 - cost_percent}% time."
    )


def recommendations(table, total_cost, makespan):
    items = []
    if table.empty:
        return ["R7 - Infeasible Distribution Plan: No feasible distribution plan was found under the current constraints."]

    average_utilization = table["Utilization (%)"].mean()
    if total_cost > 250:
        items.append(
            f"R1 - High Transportation Cost: The current cost is {total_cost:.2f} SAR. "
            "Consider increasing the cost priority and testing the revised plan."
        )
    if makespan > 300:
        items.append(
            f"R2 - Long Delivery Time: The current Delivery Time is {makespan:.2f} minutes. "
            "Consider increasing the time priority and testing the revised plan."
        )
    low_utilization = table[table["Utilization (%)"] < 50]
    if not low_utilization.empty:
        for _, row in low_utilization.iterrows():
            items.append(
                f"R3 - Low Vehicle Utilization: {row['Truck']} is operating at "
                f"{row['Utilization (%)']}% capacity utilization. Consider testing whether "
                "its deliveries can be reassigned."
            )
    if average_utilization < 60:
        items.append(
            f"R3 note: Average vehicle utilization is {average_utilization:.1f}%. "
            "Consider testing a scenario with fewer trucks or different weights."
        )
    total_load = table["Load (kg)"].sum()
    fleet_capacity = sum(truck["capacity"] for truck in TRUCKS.values())
    if total_load > fleet_capacity:
        items.append(
            "R4 - Limited Fleet Capacity: Scheduled demand exceeds available fleet capacity."
        )
    if any(value > 600 for value in st.session_state.get("demand", {}).values()):
        items.append(
            "R5 - Carried-over Customer Demand: A station exceeds the daily scheduling limit "
            "of 600 bottles and may require carry-over to the next day."
        )
    if (table["Return Time (min)"] >= 510).any():
        items.append(
            "R6 - Limited Operating Time: A truck has 30 minutes or less before the "
            "5:00 PM return deadline. Consider testing a higher time priority."
        )
    if not items:
        items.append(
            "No additional recommendations were activated under the current evaluation criteria."
        )
    return items


def infeasible_recommendations(requested_demand, scheduled_demand):
    recommendations_list = []
    total_requested = sum(requested_demand.values())
    total_scheduled = sum(scheduled_demand.values())
    fleet_bottles = sum(truck["capacity"] for truck in TRUCKS.values()) // BOTTLE_WEIGHT

    overflow = {
        station: value - 600
        for station, value in requested_demand.items()
        if value > 600
    }
    if overflow:
        details = ", ".join(f"{station}: {amount} bottles" for station, amount in overflow.items())
        recommendations_list.append(
            f"R1 - Carry-over Demand: The daily limit is 600 bottles per station. "
            f"The following quantities should be moved to the next day: {details}."
        )
    if total_requested > fleet_bottles:
        recommendations_list.append(
            f"R2 - Insufficient Fleet Capacity: Requested demand is {total_requested} bottles, "
            f"while the available fleet can carry about {fleet_bottles} bottles per day. "
            "Reduce today's demand or add another truck."
        )
    if total_scheduled <= fleet_bottles and not overflow:
        recommendations_list.append(
            "R3 - Route or Working-Time Constraint: Demand fits the total fleet capacity, "
            "but no feasible combination of routes satisfies every truck capacity and 5:00 PM "
            "return constraint. Try different truck choices or reduce demand at the most distant stations."
        )
    recommendations_list.append(
        "R4 - What-if Test: Try Change Truck Choices and compare a larger-capacity fleet "
        "or adjust the Cost-Time priorities before running the model again."
    )
    return recommendations_list


def sync_time_weight():
    st.session_state["time_slider"] = 100 - st.session_state["cost_slider"]


def sync_cost_weight():
    st.session_state["cost_slider"] = 100 - st.session_state["time_slider"]


st.title("Intelligent Decision Support System for Smart Vehicle Allocation and Distribution Planning")
st.caption("An intelligent system for selecting vehicles, assigning customer stations, and planning efficient delivery routes.")

with st.sidebar:
    st.header("Inputs")
    dataset_upload = st.file_uploader("Upload dataset", type=["xlsx"])
    matrix_upload = st.file_uploader("Upload travel-time matrix", type=["csv", "xls"])
    st.subheader("Optimization Priorities")
    if "cost_slider" not in st.session_state:
        st.session_state["cost_slider"] = 50
    if "time_slider" not in st.session_state:
        st.session_state["time_slider"] = 50

    cost_percent = st.slider(
        "Cost weight (%)",
        min_value=0,
        max_value=100,
        step=5,
        key="cost_slider",
        on_change=sync_time_weight,
    )
    time_percent = st.slider(
        "Time weight (%)",
        min_value=0,
        max_value=100,
        step=5,
        key="time_slider",
        on_change=sync_cost_weight,
    )
    st.write(f"Total weight: {cost_percent + time_percent}%")

    st.markdown("#### Operational Information")
    st.markdown(
        "- **Departure:** 8:00 AM\n"
        "- **Return deadline:** 5:00 PM\n"
        "- **Maximum route:** 540 minutes\n"
        "- **Unloading:** 10 sec/bottle\n"
        "- **Trips:** One per truck/day\n"
        "- **Reloading:** Not allowed midday"
    )

default_dataset = Path("full_dataset_large(1).xlsx")
default_matrix = Path("travel_time_matrix_seconds.xls")

if dataset_upload is not None and matrix_upload is not None:
    dataset_source = dataset_upload
    matrix_source = matrix_upload
elif default_dataset.exists() and default_matrix.exists():
    dataset_source = str(default_dataset)
    matrix_source = str(default_matrix)
else:
    st.info("Upload the dataset and travel-time matrix from the sidebar.")
    st.stop()

try:
    travel_matrix, distances = load_files(dataset_source, matrix_source)
except Exception as error:
    st.error(f"Unable to read input files: {error}")
    st.stop()

customers = [location for location in travel_matrix.index if location != "Depot"]

st.subheader("Scheduled Demand")
cols = st.columns(len(customers))
demand = {}
for col, customer in zip(cols, customers):
    entered_value = col.number_input(
        customer,
        min_value=0,
        max_value=2000,
        value={"S1": 100, "S2": 300, "S3": 100, "S4": 400, "S5": 400, "S6": 300}.get(customer, 0),
        step=10,
    )
    demand[customer] = int(entered_value)

if st.button("Run MILP Optimization", type="primary"):
    requested_demand = demand.copy()
    active_customers = [customer for customer in customers if demand[customer] > 0]
    if not active_customers:
        st.warning("Enter demand for at least one customer.")
        st.stop()

    total_weight = sum(requested_demand.values()) * BOTTLE_WEIGHT
    for customer, value in demand.items():
        if value > 600:
            st.info(f"{customer}: 600 bottles will be delivered today; {value - 600} bottles will be carried over to the next day.")

    demand = {customer: min(value, 600) for customer, value in requested_demand.items()}
    fleet_capacity = sum(truck["capacity"] for truck in TRUCKS.values())
    solution = None
    if total_weight > fleet_capacity:
        st.error("The total demand exceeds the available fleet capacity.")
        st.session_state["solution"] = (pd.DataFrame(), 0.0, 0.0)
        st.session_state["demand"] = demand.copy()
        st.session_state["requested_demand"] = requested_demand.copy()
        st.session_state["active_customers"] = active_customers.copy()
        st.session_state["cost_percent"] = cost_percent
        st.session_state["solver_status"] = "Infeasible"
    else:
        with st.spinner("Solving MILP..."):
            routes = create_routes(active_customers, demand, travel_matrix, distances)
            solution = solve(
                routes,
                active_customers,
                demand,
                cost_percent / 100,
                time_percent / 100,
            )

    if solution is None:
        if total_weight <= fleet_capacity:
            st.error("Solver status: Infeasible")
        st.session_state["solution"] = (pd.DataFrame(), 0.0, 0.0)
        st.session_state["demand"] = demand.copy()
        st.session_state["requested_demand"] = requested_demand.copy()
        st.session_state["active_customers"] = active_customers.copy()
        st.session_state["cost_percent"] = cost_percent
        st.session_state["solver_status"] = "Infeasible"
    else:
        solution_table, total_cost, makespan = solution
        st.session_state["solution"] = solution
        st.session_state["demand"] = demand.copy()
        st.session_state["requested_demand"] = requested_demand.copy()
        st.session_state["active_customers"] = active_customers.copy()
        st.session_state["cost_percent"] = cost_percent
        st.session_state["solver_status"] = "Optimal"
        st.success("Solver status: Optimal")

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Total Cost", f"{total_cost:.2f} SAR")
        metric2.metric("Delivery Time", f"{makespan:.2f} min")
        metric3.metric("Trucks Used", len(solution_table))

        st.subheader("Recommended Distribution Plan")
        st.dataframe(solution_table, use_container_width=True, hide_index=True)

        st.download_button(
            "Download MILP Solution",
            solution_table.to_csv(index=False).encode("utf-8"),
            "milp_solution.csv",
            "text/csv",
        )

        st.subheader("Automatic Explanation")
        st.write(
            explanation_text(solution_table, total_cost, makespan, demand, cost_percent)
        )

        with st.expander("Travel-Time Prediction Evaluation"):
            try:
                metrics = evaluate_travel_time_model(dataset_source)
                if metrics is None:
                    st.info("The dataset does not contain the columns required for prediction evaluation.")
                else:
                    st.write(f"R²: {metrics['r2']:.4f}")
                    st.write(f"MSE: {metrics['mse']:.2f} minutes²")
                    st.write(f"MAE: {metrics['mae']:.2f} minutes")
                    st.caption("These measures compare estimated travel time with the test-set travel time.")
            except Exception as error:
                st.warning(f"Prediction evaluation unavailable: {error}")


if "solution" in st.session_state:
    saved_table, saved_cost, saved_makespan = st.session_state["solution"]
    saved_demand = st.session_state["demand"]
    requested_demand = st.session_state.get("requested_demand", saved_demand)
    saved_cost_percent = st.session_state["cost_percent"]

    if saved_table.empty:
        st.divider()
        st.header("Operational Recommendations")
        st.warning("No feasible distribution plan was generated under the current inputs.")
        for item in infeasible_recommendations(requested_demand, saved_demand):
            st.info(item)
        st.stop()

    st.divider()
    st.header("Decision Support")

    explanation_tab, recommendation_tab, what_if_tab = st.tabs(
        ["Detailed Explanations", "Recommendations", "What-if Scenarios"]
    )

    with explanation_tab:
        question = st.selectbox(
            "Select a question",
            [
                "Why were some available trucks not selected?",
                "Why was this truck selected for these deliveries?",
                "Why were multiple customer stations assigned to the same truck?",
                "Why was this delivery route selected?",
                "Why is the utilization of a truck low?",
                "What determines the delivery time?",
                "Does giving more priority to delivery time mean the system will use more trucks?",
                "Why might actual delivery times differ from predicted times?",
            ],
        )

        if question == "Why were some available trucks not selected?":
            st.write(
                f"The model selected {len(saved_table)} truck(s) because the selected fleet "
                f"can serve the scheduled demand while respecting capacity and return-time "
                f"constraints. Using another truck would add a fixed operating cost of 50 SAR."
            )
        elif question == "Why was this truck selected for these deliveries?":
            truck_details = []
            for _, row in saved_table.iterrows():
                truck_details.append(
                    f"{row['Truck']} carries {row['Load (kg)']:.0f}/{row['Capacity (kg)']:.0f} kg "
                    f"({row['Utilization (%)']:.1f}% utilization), with Delivery Time "
                    f"{row['Delivery Time (min)']:.2f} minutes and Return Time "
                    f"{row['Return Time (min)']:.2f} minutes"
                )
            st.write(
                f"The model selected {len(saved_table)} truck(s), not just one. "
                "Each selected truck satisfies its capacity and 5:00 PM return constraints. "
                "The selected plan also considers the fixed 50 SAR operating cost, fuel efficiency, "
                "and the chosen Cost-Time priorities."
            )
            for detail in truck_details:
                st.write(f"- {detail}.")
        elif question == "Why were multiple customer stations assigned to the same truck?":
            st.write(
                "Multiple stations are assigned to one truck when their combined load fits "
                "the truck capacity and the resulting route remains feasible. This can reduce "
                "the number of 50 SAR fixed truck costs while still satisfying the return deadline."
            )
        elif question == "Why was this delivery route selected?":
            longest = saved_table.loc[saved_table["Delivery Time (min)"].idxmax()]
            st.write(
                f"The route {longest['Route']} was selected because it covers its assigned "
                f"stations within the truck capacity and returns by the deadline. Its Delivery "
                f"Time is {longest['Delivery Time (min)']:.2f} minutes, Return Time is "
                f"{longest['Return Time (min)']:.2f} minutes, and estimated cost is "
                f"{longest['Cost (SAR)']:.2f} SAR. These values are evaluated using the selected "
                "Cost-Time priorities."
            )
        elif question == "Why is the utilization of a truck low?":
            low = saved_table.loc[saved_table["Utilization (%)"].idxmin()]
            st.write(
                f"{low['Truck']} has the lowest utilization at {low['Utilization (%)']:.1f}% "
                f"({low['Load (kg)']:.0f} kg of {low['Capacity (kg)']:.0f} kg). The model kept "
                "this truck assignment because moving the station to another available truck "
                "would violate capacity, route feasibility, or increase the weighted cost-time objective."
            )
        elif question == "What determines the delivery time?":
            st.write(
                f"Delivery Time is the travel time from the depot through the final customer "
                f"plus unloading time. For this plan, the latest Delivery Time is "
                f"{saved_makespan:.2f} minutes. Return travel is not included."
            )
        elif question == "Does giving more priority to delivery time mean the system will use more trucks?":
            st.write(
                "Not necessarily. Increasing time priority may change truck selection or routes, "
                "but the actual result depends on capacity, route times, and fixed truck costs. "
                "A what-if run is required to confirm the impact."
            )
        elif question == "Why might actual delivery times differ from predicted times?":
            st.write(
                "Actual times may differ because traffic, weather, service conditions, and "
                "other operational events can change after planning."
            )
        else:
            st.write(
                "Total cost = fixed cost for each used truck + diesel fuel cost. "
                f"The resulting total is {saved_cost:.2f} SAR."
            )

    with recommendation_tab:
        st.subheader("Operational Recommendations")
        for item in recommendations(saved_table, saved_cost, saved_makespan):
            st.info(item)

    with what_if_tab:
        st.subheader("Test an Alternative Scenario")
        scenario_type = st.selectbox(
            "Select a scenario",
            [
                "S1 - Change Cost-Time Priorities",
                "S2 - Change Truck Choices",
                "S4 - Test Alternative Delivery Route",
                "S6 - Change Loading and Unloading Time",
            ],
        )

        scenario_cost_percent = saved_cost_percent
        scenario_demand = saved_demand.copy()
        scenario_fleet = TRUCKS
        scenario_unloading = UNLOADING_SECONDS
        fixed_route = None

        if scenario_type.startswith("S1"):
            scenario_time_percent = st.slider(
                "Scenario time priority (%)", 0, 100,
                100 - int(saved_cost_percent), 5,
                key="scenario_time_weight_s1",
            )
            scenario_cost_percent = 100 - scenario_time_percent
            st.write(f"Scenario cost priority: {scenario_cost_percent}%")
        elif scenario_type.startswith("S2"):
            available = st.multiselect(
                "Available trucks",
                list(TRUCKS.keys()),
                default=list(TRUCKS.keys()),
                key="available_trucks_s2",
            )
            scenario_fleet = {name: TRUCKS[name] for name in available}
        elif scenario_type.startswith("S4"):
            route_rows = saved_table["Route"].tolist()
            selected_route = st.selectbox("Select a current route", route_rows, key="route_s4")
            route_customers = selected_route.replace("Depot -> ", "").replace(" -> Depot", "").split(" -> ")
            fixed_route = st.multiselect(
                "Alternative visiting sequence",
                route_customers,
                default=route_customers,
                key="alternative_route_s4",
            )
        elif scenario_type.startswith("S6"):
            scenario_unloading = st.number_input(
                "Unloading time per bottle (seconds)", 0, 120, 10, 5,
                key="unloading_time_s6",
            )

        if st.button("Run What-if Scenario"):
            scenario_customers = [
                customer for customer, value in scenario_demand.items() if value > 0
            ]
            if not scenario_customers:
                st.error("At least one customer station must have positive demand.")
                st.stop()
            if not scenario_fleet:
                st.error("Select at least one truck choice.")
                st.stop()

            if fixed_route is not None:
                if not fixed_route:
                    st.error("Select at least one customer for the alternative route.")
                    st.stop()
                sequence = ["Depot"] + fixed_route + ["Depot"]
                route_bottles = sum(scenario_demand[c] for c in fixed_route)
                route_distance = sum(
                    distances[(sequence[i], sequence[i + 1])]
                    for i in range(len(sequence) - 1)
                )
                route_travel = sum(
                    travel_matrix.loc[sequence[i], sequence[i + 1]]
                    for i in range(len(sequence) - 1)
                ) / 60
                delivery_travel = sum(
                    travel_matrix.loc[sequence[i], sequence[i + 1]]
                    for i in range(len(sequence) - 2)
                ) / 60
                delivery_time = delivery_travel + route_bottles * UNLOADING_SECONDS / 60
                return_time = route_travel + route_bottles * UNLOADING_SECONDS / 60
                feasible_truck_costs = [
                    FIXED_COST + route_distance / truck["efficiency"] * FUEL_PRICE
                    for truck in TRUCKS.values()
                    if route_bottles * BOTTLE_WEIGHT <= truck["capacity"]
                ]
                original_row = saved_table.loc[
                    saved_table["Route"] == selected_route
                ].iloc[0]
                alternative_cost = min(feasible_truck_costs) if feasible_truck_costs else np.nan
                st.success("Alternative route evaluated.")
                st.write(f"Original route: {selected_route}")
                st.write(f"Alternative route: {' -> '.join(sequence)}")
                route_comparison = pd.DataFrame({
                    "Measure": [
                        "Estimated Cost (SAR)",
                        "Delivery Time (min)",
                        "Delivery Completion",
                        "Return Time (min)",
                        "Feasible",
                    ],
                    "Original Plan": [
                        original_row["Cost (SAR)"],
                        original_row["Delivery Time (min)"],
                        original_row["Delivery Completion"],
                        original_row["Return Time (min)"],
                        True,
                    ],
                    "Alternative Plan": [
                        round(alternative_cost, 2) if not np.isnan(alternative_cost) else None,
                        round(delivery_time, 2),
                        clock_time(delivery_time),
                        round(return_time, 2),
                        bool(return_time <= MAX_ROUTE_MINUTES),
                    ],
                })
                st.dataframe(route_comparison, hide_index=True, use_container_width=True)
                st.stop()

            scenario_routes = create_routes(
                scenario_customers, scenario_demand, travel_matrix, distances, scenario_unloading
            )
            scenario_solution = solve(
                scenario_routes, scenario_customers, scenario_demand,
                scenario_cost_percent / 100,
                (100 - scenario_cost_percent) / 100,
                fleet=scenario_fleet,
            )

            if scenario_solution is None:
                st.error("The what-if scenario is infeasible.")
            else:
                scenario_table, scenario_cost, scenario_makespan = scenario_solution
                comparison = pd.DataFrame({
                    "Measure": [
                        "Total Cost (SAR)",
                        "Delivery Time (min)",
                        "Trucks Used",
                    ],
                    "Original Plan": [
                        round(saved_cost, 2),
                        round(saved_makespan, 2),
                        len(saved_table),
                    ],
                    "What-if Plan": [
                        round(scenario_cost, 2),
                        round(scenario_makespan, 2),
                        len(scenario_table),
                    ],
                })
                st.success("What-if scenario solved successfully.")
                st.dataframe(comparison, hide_index=True, use_container_width=True)
                st.subheader("What-if Routes")
                st.dataframe(scenario_table, hide_index=True, use_container_width=True)
