# PawBridge

[Open the simulator](https://jhs2023.github.io/pawbridge-rescue/)

Help a donor choose which rescue campaigns to complete before their deadlines. All six cases, gifts and sponsor pledges are simulated. The app has no payment or tracking integration.

## Try it
Compare the three plans at RM40. Switch the gift pace, then try RM35 under Steady. Simulate a gift and reconcile the receipt in Sponsor desk. Change the donation history in Rescuer lab to see a fresh recommendation.

## Reproduce
Open index.html in a browser. No build or network is required for inference.

Run PawBridge.ipynb from start to finish, or run python model.py with NumPy and SciPy. Both export model.json and stress.csv. Run python build.py in this directory to embed the results into index.html. Run python check.py with Python Playwright and CHROME set to a Chromium executable for offline regression tests. The script creates screenshots in the working directory.

The risk-aware policy maximizes expected additional completions under a fixed donor budget. It uses a Gamma–Poisson predictive distribution and exact 0/1 knapsack. Variable pace combines ten scenarios, fitted to independent synthetic data. The five stress tests do not establish real-world fundraising lift. See the notebook for model assumptions and limitations. Economics.csv contains hypothetical monthly scenarios.

ChatGPT and Codex assisted with design, implementation, testing and documentation. All data are synthetic. No live animal records, API keys or payment details are needed.
