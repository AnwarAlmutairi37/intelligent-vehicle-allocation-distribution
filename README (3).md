# Intelligent Decision Support System for Smart Vehicle Allocation and Distribution Planning

A decision support system for smart vehicle allocation and water-bottle distribution planning using a Mixed-Integer Linear Programming (MILP) model. The system selects vehicles, assigns customer stations, evaluates delivery routes, estimates transportation cost and delivery time, and supports alternative what-if scenarios.

## Main Features

- MILP-based fleet and route optimization.
- Cost and time priorities controlled by two linked sliders.
- Automatic cost, fuel, capacity, utilization, delivery-time, and return-time calculations.
- Delivery completion time shown for each selected truck.
- Operational information displayed in the interface.
- Detailed explanations of truck, station, and route decisions.
- Recommendations for normal and infeasible solutions.
- What-if scenarios:
  - Change Cost-Time Priorities.
  - Change Truck Choices.
  - Test Alternative Delivery Route.
  - Change Loading and Unloading Time.
- Travel-time prediction evaluation using R², MSE, and MAE when the required dataset columns are available.
- Downloadable MILP solution table.

## Project Files

```text
streamlit_app.py                    Main Streamlit application
requirements.txt                    Python dependencies
full_dataset_large(1).xlsx          Travel-time prediction dataset
travel_time_matrix_seconds.xls      Travel-time matrix used by the MILP model
```

## Fleet Assumptions

| Truck | Capacity | Fuel efficiency |
|---|---:|---:|
| Large | 6,000 kg | 5.5 km/L |
| Medium | 4,000 kg | 5.0 km/L |
| Small 1 | 3,000 kg | 4.5 km/L |
| Small 2 | 3,000 kg | 4.5 km/L |

Additional assumptions:

- Departure time is 8:00 AM.
- Every truck must return to the depot by 5:00 PM.
- The maximum route duration is 540 minutes.
- Unloading takes 10 seconds per bottle.
- Each truck performs at most one trip per day.
- Mid-day reloading is not allowed.
- The fixed operating cost is 50 SAR per used truck.
- Diesel price is 1.79 SAR per litre.

## Run Locally

Create or activate a Python environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run streamlit_app.py
```

The application will open in the browser at the local Streamlit address.

## Inputs

The application accepts:

1. An XLSX dataset containing travel-time prediction data.
2. A CSV or XLS travel-time matrix containing locations such as `Depot`, `S1`, `S2`, and other customer stations.
3. Customer demand in bottles.
4. Cost and time optimization weights whose total is always 100%.

When a station demand exceeds 600 bottles, the system schedules up to 600 bottles for the current day and identifies the remaining quantity as carry-over demand for the next day.

## Optimization Output

The recommended plan reports:

- Selected truck and route.
- Number of bottles and total load.
- Truck capacity and utilization.
- Delivery time excluding the return trip.
- Expected delivery completion time.
- Return time including the trip back to the depot.
- Estimated transportation cost.
- Solver status: `Optimal` or `Infeasible`.

## Deployment

The application can be deployed through Streamlit Cloud by connecting the GitHub repository and selecting `streamlit_app.py` as the main file. The `requirements.txt` file must be located in the repository root.

## Limitations

- The current version does not include an animated truck simulation.
- An interactive route map requires geographic coordinates or a road-network data source, which are not included in the current dataset.
- Customer stations are represented by the identifiers available in the dataset, such as `S1` and `S2`.
