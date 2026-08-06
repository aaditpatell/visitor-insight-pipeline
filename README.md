# Visitor Insight Pipeline

a python data analytics project that cleans, analyzes, and visualizes visitor data to support data-informed decision-making. covers the full analytics lifecycle across ticketing, survey responses, and audience engagement for a large venue operation !

## what it does !

- **data cleaning**: removes duplicates, handles missing values, caps outliers, and validates records across two datasets (ticketing + surveys) ((a cool feature implemented with the help of my probability & statistics TA was when inputting new values for null cases it uses the median instead of the mean as it is less likely to be skewed by outliers!)
- **analysis**: monthly visitor trends, revenue tracking, ticket type breakdowns, satisfaction scoring by demographics, recommendation rates, and discovery channel analysis
- **visualization**: produces charts (bar, line, pie, horizontal bar) using matplotlib for easy understanding
- **reporting**: generates a summary report with key findings and actionable recommendations

## tech Stack

- Python (pandas, numpy, matplotlib)
- CSV data ingestion and cleaning
- Statistical analysis and aggregation
- Data visualization

## project structure & stuff

```
visitor-insight-pipeline/
    data/
        ticketing_data.csv
        survey_data.csv
    output/
        monthly_overview.png
        ticket_types.png
        satisfaction_analysis.png
        recommendations.png
        discovery_channels.png
        summary_report.txt
    generate_data.py
    analyze.py
    requirements.txt
    README.md
```

## how to run

```bash
pip install pandas numpy matplotlib
python generate_data.py
python analyze.py
```

outputs are saved to the `output/` directory.

## sample Outputs

the analysis produces:
- Monthly visitor count and revenue trends
- Visitor breakdown by ticket type and purchase channel
- Satisfaction scores segmented by age group and visit reason
- Recommendation likelihood distribution
- Discovery channel analysis (how visitors found the venue)
- A text-based summary report with key findings and recommendations
