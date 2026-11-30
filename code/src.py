from pathlib import Path
import pandas as pd
import streamlit as st

from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

st.set_page_config(page_title="Grocery Price Comparison", layout="wide")

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

st.title("Grocery Price Comparison: Analyzing Price Variations Across Stores")

#Exploratory analysis
# - Identification and handling of missing values
# - Detection of outliers or anomalies
# - Use of group-by / aggregation and descriptive statistics
# - Simply dropping data without justification is not acceptable.


BASE_DIR = Path(__file__).resolve().parent.parent    
DATA_PATH = BASE_DIR / "dataset" / "grocery_chain_data.csv"
df = load_data(DATA_PATH)

st.markdown("## DATASET OVERVIEW")

st.write("#### Dataset:")
st.write(df)

st.write("#### Dataset with selected columns:")
st.write("Selected columns are store_name, product_name, aisle, unit_price. These are" \
" what we will focus on for our analysis.")
cols = ["store_name", "product_name", "aisle", "unit_price"]
st.write(df[cols].head())

st.write("#### Number of unique values on selected columns:")

unique_counts = df[cols].nunique().reset_index()
unique_counts.columns = ["Column", "Number of unique values"]

st.dataframe(
    unique_counts,
    hide_index=True,
    width="stretch",
    column_config={
        "Column": st.column_config.TextColumn("Column", width="large"),
        "Number of unique values": st.column_config.NumberColumn("Number of unique values", format="%d"),
    },
)

st.write("#### All store names:")
st.write(df["store_name"].unique())

#missing values
st.write("## MISSING VALUES OVERVIEW")
st.write("#### Missing values in the original data:")

missing = df.isna().sum().reset_index()
missing.columns = ["Column", "Number of missing values"]

st.dataframe(
    missing,
    hide_index=True,
    width="stretch",
    column_config={
        "Column": st.column_config.TextColumn("Column", width="large"),
        "Number of missing values": st.column_config.NumberColumn("Number of missing values", format="%d"),
    },
)

#fix the missing store
st.write("#### Handling missing store names")
n_missing = df["store_name"].isna().sum()
st.write(
    f"{n_missing} rows have no store name. "
    "The store cannot be worked out from the other columns, and guessing would put prices "
    "under the wrong store. These rows are labelled 'Unknown' and kept in the dataset, "
    "but left out of store-vs-store comparisons."
)
df["store_name"] = df["store_name"].fillna("Unknown")
st.write("Store names after handling:")
st.write(df["store_name"].unique())

#new dataframe without unknown store names
known = df[df["store_name"] != "Unknown"]

st.write("Missing values remaining:", int(df.isna().sum().sum()))

#duplicate rows
st.write("#### Number of duplicated rows:", known.duplicated().sum())
st.write("There are no duplicated rows in the dataset.")

st.write("#### Different products each store carries")

store_products = (
    known.groupby("store_name")["product_name"]
    .nunique()
    .sort_values(ascending=False)
    .reset_index()
)
store_products.columns = ["Store", "Products"]

total_products = known["product_name"].nunique()
most = store_products.iloc[0]
least = store_products.iloc[-1]

if (store_products["Products"] == total_products).all():
    st.write(
        f"All {len(store_products)} stores carry all {total_products} products, "
        "so every product can be compared across every store without removing any data."
    )
else:
    st.write(
        f"{most['Store']} carries the most products ({most['Products']} of {total_products}), "
        f"while {least['Store']} carries the fewest ({least['Products']}). "
        "A product is only compared between the stores that sell it. "
        "No rows are removed; missing products are left out of the comparison for that store only."
    )

st.dataframe(
    store_products,
    hide_index=True,
    width="stretch",
    column_config={
        "Store": st.column_config.TextColumn("Store", width="large"),
        "Products": st.column_config.ProgressColumn(
            f"Different products (out of {total_products})",
            format="%d",
            min_value=0,
            max_value=total_products,
        ),
    },
)

coverage = pd.crosstab(known["product_name"], known["store_name"])
st.write(coverage)

#Outliers or Anomalies
st.write("## OUTLIERS AND ANOMALIES")

st.write("#### Logical errors in the money columns")
negative_final = (df["final_amount"] < 0).sum()
discount_too_big = (df["discount_amount"] > df["total_amount"]).sum()
st.write("Negative final_amount:", negative_final)
st.write("Discount larger than total:", discount_too_big)
st.write(
    "These are errors in final_amount, not in unit_price. The analysis compares unit_price, "
    "so these rows are kept and reported rather than removed."
)

st.write("#### Unusual unit prices within each product (IQR rule)")

def iqr_flag(s):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)

df["price_outlier"] = df.groupby("product_name")["unit_price"].transform(iqr_flag).astype(bool)

st.write("##### Prices flagged as outliers:", df["price_outlier"].sum())
st.write("There are no outliers in the unit_price column for the products sold by the stores." \
" The IQR rule was applied to each product's unit_price, and any prices outside 1.5 times the interquartile range were flagged as outliers." \
" Since there are no outliers, all data will be used in the analysis."
)

st.write("#### Unusual prices for a product within the same store")
st.write(
    "This compares each price only to the same product at the same store. "
    "It catches single unusual prices, like one very expensive apple at one store, "
    "that could raise that store's average."
)

df["store_product_outlier"] = (
    df.groupby(["store_name", "product_name"])["unit_price"]
    .transform(iqr_flag)
    .astype(bool)
)
known = df[df["store_name"] != "Unknown"]   # refresh so known has the new column

n_flagged = int(known["store_product_outlier"].sum())
st.write("##### Prices flagged:", n_flagged)

if n_flagged == 0:
    st.write("No product has an unusual price within any store, so no single price is distorting a store's results.")
else:
    # Which store/product combinations have outliers
    flagged_summary = (
        known[known["store_product_outlier"]]
        .groupby(["store_name", "product_name"])
        .size()
        .reset_index(name="Flagged prices")
        .rename(columns={"store_name": "Store", "product_name": "Product"})
        .sort_values("Flagged prices", ascending=False)
    )
    st.dataframe(flagged_summary, hide_index=True, width="stretch")

    st.write("Flagged rows:")
    st.dataframe(
        known.loc[known["store_product_outlier"], cols].sort_values(["store_name", "product_name"]),
        hide_index=True,
        width="stretch",
    )

    # Does removing them change the results?
    st.write("##### Do the flagged prices change the store averages?")
    impact = pd.DataFrame({
        "Mean with all prices": known.groupby("store_name")["unit_price"].mean(),
        "Mean without flagged": known[~known["store_product_outlier"]].groupby("store_name")["unit_price"].mean(),
        "Median with all prices": known.groupby("store_name")["unit_price"].median(),
    }).round(2)
    impact["Change in mean"] = (impact["Mean without flagged"] - impact["Mean with all prices"]).round(2)
    st.dataframe(impact, width="stretch")

    st.write("#### Is each product always in the same aisle?")
aisle_per_product = (
    df.groupby("product_name")["aisle"]
    .agg(Aisles_used="nunique", Most_common=lambda s: s.mode()[0],
         Share_in_most_common=lambda s: round(s.value_counts(normalize=True).iloc[0] * 100, 1))
    .reset_index()
    .rename(columns={"product_name": "Product"})
)
st.dataframe(aisle_per_product, hide_index=True, width="stretch")


#Putting each product into a category based on its name, rather than the aisle column, which is unreliable.
category_map = {
    # Produce
    "Apples": "Produce", "Bananas": "Produce", "Carrots": "Produce",
    "Onions": "Produce", "Potatoes": "Produce", "Tomatoes": "Produce",
    # Dairy & chilled
    "Milk": "Dairy & Chilled", "Cheese": "Dairy & Chilled", "Yogurt": "Dairy & Chilled",
    "Eggs": "Dairy & Chilled", "Orange Juice": "Dairy & Chilled",
    # Meat & seafood
    "Chicken Breast": "Meat & Seafood", "Ground Beef": "Meat & Seafood", "Salmon": "Meat & Seafood",
    # Pantry & bakery
    "Bread": "Pantry & Bakery", "Cereal": "Pantry & Bakery",
    "Pasta": "Pantry & Bakery", "Rice": "Pantry & Bakery",
}

df["category"] = df["product_name"].map(category_map)
known = df[df["store_name"] != "Unknown"]

st.write(
    "The aisle column is not reliable: every product appears in all 11 aisles, and no product "
    "has more than 19% of its rows in any one aisle. A product's category does not change, so "
    "these aisle values are treated as data errors. Each product was given a category based on "
    "its name instead. The original aisle column is kept in the dataset but not used for "
    "category comparisons. No rows were removed."
)

category_check = df.groupby("category")["product_name"].unique().apply(", ".join).reset_index()
category_check.columns = ["Category", "Products"]
st.dataframe(category_check, hide_index=True, width="stretch")

#Descriptive statistics
st.write("## DESCRIPTIVE STATISTICS")

st.write("#### Unit price overall")
overall = known["unit_price"].describe().round(2).reset_index()
overall.columns = ["Statistic", "Unit price"]

st.dataframe(
    overall,
    hide_index=True,
    width="stretch",
    column_config={
        "Statistic": st.column_config.TextColumn("Statistic", width="medium"),
        "Unit price": st.column_config.NumberColumn("Unit price", width="large"),
    },
)
st.write("#### When comparing prices by aisle, products are grouped by category will be used instead for better"
" better representation of data. The aisle column is unreliable, as each product appears in all aisles and no product has more than 19% of its rows in any one aisle. ")

st.write("#### Unit price by store")
st.dataframe(known.groupby("store_name")["unit_price"].describe().round(2), width="stretch")

st.write("#### Unit price by category")
st.dataframe(known.groupby("category")["unit_price"].describe().round(2), width="stretch")

st.write("## STORE PRICE COMPARISON")

st.write("#### Median price of each product at each store")
price_table = known.pivot_table(index="product_name", columns="store_name",
                                values="unit_price", aggfunc="median").round(2)
st.dataframe(price_table, width="stretch")

# Price index: store's median price ÷ that product's median across stores
prod_store = known.groupby(["product_name", "category", "store_name"])["unit_price"].median().reset_index()
prod_store["price_index"] = prod_store["unit_price"] / prod_store.groupby("product_name")["unit_price"].transform("median")


st.write("#### Which stores are more expensive overall?")
st.write(
    "A price index of 1 is the typical price. Above 1 is more expensive than typical, "
    "and below 1 is cheaper."
)

store_rank = (
    prod_store.groupby("store_name")["price_index"]
    .mean()
    .sort_values()                 # cheapest first
    .round(3)
    .reset_index()
)
store_rank.columns = ["Store", "Price index"]
store_rank["vs typical"] = (store_rank["Price index"] - 1) * 100

st.dataframe(
    store_rank,
    hide_index=True,
    width="stretch",
    column_config={
        "Store": st.column_config.TextColumn("Store", width="large"),
        "Price index": st.column_config.NumberColumn("Price index", format="%.3f"),
        "vs typical": st.column_config.NumberColumn("vs typical", format="%+.1f%%"),
    },
)
st.write("#### Is a store consistently expensive across categories?")
st.write(
    "Each cell is the store's average price index in that category. "
    "Above 1 means more expensive than typical, and below 1 means cheaper. "
    "A store is consistently expensive if most of its row is above 1."
    "This is used with the new category column, rather than the aisle column, which is unreliable."
)

store_category_index = prod_store.pivot_table(
    index="store_name", columns="category", values="price_index", aggfunc="mean"
)
store_category_index["Overall"] = prod_store.groupby("store_name")["price_index"].mean()
store_category_index = store_category_index.sort_values("Overall").round(3)   # cheapest store first

st.dataframe(store_category_index, width="stretch")



st.write("## Statistical Analysis & Hypothesis Testing")
#You must perform at least one formal statistical analysis (e.g., t-test, ANOVA, Chi-square test, correlation analysis)
#For each test: State the null hypothesis;
#Explain why the test is appropriate;
#report test statistic and p-value;
#interpret the result in context.

ALPHA = 0.05

st.write("## STATISTICAL ANALYSIS")
st.write(f"All tests use a significance level of α = 0.05.")

# Test 1: Friedman test (Q1)
st.write("### Test 1: Do stores charge different prices for the same products? (Friedman test)")

st.write(
    "**Null hypothesis (H₀):** For the same products, the median price is the same at every store.  \n"
    "**Alternative hypothesis (H₁):** At least one store charges systematically different prices for the same products."
)
st.write(
    "**Why this test is appropriate:** Every product is sold at every store, so each product is "
    "measured once per store. This is a matched (blocked) design, like repeated measurements on "
    "the same subjects. The Friedman test compares stores *within each product*, so a store is not "
    "made to look expensive just because it sold more expensive products. It is also non-parametric, "
    "so it does not assume prices are normally distributed."
)

# Rows = products, columns = stores, values = median price
friedman_table = known.pivot_table(
    index="product_name", columns="store_name", values="unit_price", aggfunc="median"
).dropna()

friedman_stat, friedman_p = stats.friedmanchisquare(
    *[friedman_table[store] for store in friedman_table.columns]
)

c1, c2, c3 = st.columns(3)
c1.metric("Friedman χ² statistic", f"{friedman_stat:.3f}")
c2.metric("p-value", f"{friedman_p:.4f}")
c3.metric("Products × stores", f"{friedman_table.shape[0]} × {friedman_table.shape[1]}")

if friedman_p < ALPHA:
    st.success(
        f"**Interpretation:** p = {friedman_p:.4f} is below {ALPHA}, so we reject H₀. "
        "For the same products, at least one store charges significantly different prices from the others."
    )
else:
    st.info(
        f"**Interpretation:** p = {friedman_p:.4f} is above {ALPHA}, so we fail to reject H₀. "
        "There is no significant evidence that stores charge different prices for the same products. "
        "The differences seen in the median price table are small enough to be explained by random variation."
    )

# Test 2: Two-way ANOVA (Q2 and Q3)
st.write("### Test 2: Does price depend on store, category, and their combination? (Two-way ANOVA)")

st.write(
    "The outcome is each row's **price index**: its unit price divided by the median price of that "
    "product across all stores. This puts all products on the same scale, so a $25 salmon and a "
    "$3 banana can be compared fairly."
)

known_idx = known.copy()
known_idx["price_index_row"] = (
    known_idx["unit_price"] / known_idx.groupby("product_name")["unit_price"].transform("median")
)

st.write(
    "**Null hypotheses (H₀):**  \n"
    "1. **Store:** The average price index is the same at every store (no store is consistently more expensive).  \n"
    "2. **Category:** The average price index is the same in every category.  \n"
    "3. **Store × category (interaction):** The price differences between stores are the same in every category."
)
st.write(
    "**Why this test is appropriate:** There are two categorical factors (store and category) and "
    "one numeric outcome (price index). A two-way ANOVA tests both factors at once, and its "
    "interaction term directly answers whether the gap between stores depends on the category. "
    f"With {len(known_idx):,} rows, the ANOVA is robust to moderate departures from normality."
)

model = ols("price_index_row ~ C(store_name) * C(category)", data=known_idx).fit()
anova_table = sm.stats.anova_lm(model, typ=2)

anova_display = anova_table.rename(index={
    "C(store_name)": "Store",
    "C(category)": "Category",
    "C(store_name):C(category)": "Store × category",
    "Residual": "Residual",
}).rename(columns={"sum_sq": "Sum of squares", "df": "df", "F": "F statistic", "PR(>F)": "p-value"})
st.dataframe(anova_display.round(4), width="stretch")

def interpret(term, label, yes_text, no_text):
    f_val = anova_table.loc[term, "F"]
    p_val = anova_table.loc[term, "PR(>F)"]
    if p_val < ALPHA:
        st.success(f"**{label}:** F = {f_val:.3f}, p = {p_val:.4f} < {ALPHA}, so we reject H₀. {yes_text}")
    else:
        st.info(f"**{label}:** F = {f_val:.3f}, p = {p_val:.4f} ≥ {ALPHA}, so we fail to reject H₀. {no_text}")

interpret(
    "C(store_name)", "Store",
    "Some stores are significantly more expensive than others overall, after accounting for which products they sold.",
    "No store is significantly more or less expensive than the others overall.",
)
interpret(
    "C(category)", "Category",
    "Price indexes differ significantly between categories.",
    "Price indexes do not differ significantly between categories. This is expected, because the "
    "index already compares each product to its own typical price.",
)
interpret(
    "C(store_name):C(category)", "Store × category",
    "The price gap between stores depends on the category: a store can be expensive in one category "
    "but not in another.",
    "The price gap between stores does not depend on the category. Any store differences are "
    "similar across categories.",
)

# Robustness check: Kruskal-Wallis
st.write("#### Robustness check: Kruskal–Wallis test")
st.write(
    "ANOVA assumes roughly normal data with similar spread in each group. As a check that does not "
    "need these assumptions, the Kruskal–Wallis test compares the price index across stores using ranks.  \n"
    "**H₀:** The price index has the same distribution at every store."
)

levene_stat, levene_p = stats.levene(
    *[g["price_index_row"] for _, g in known_idx.groupby("store_name")]
)
kw_stat, kw_p = stats.kruskal(
    *[g["price_index_row"] for _, g in known_idx.groupby("store_name")]
)

c1, c2 = st.columns(2)
c1.metric("Levene test (equal spread) p-value", f"{levene_p:.4f}")
c2.metric("Kruskal–Wallis H statistic", f"{kw_stat:.3f}")
st.write(f"Kruskal–Wallis p-value: **{kw_p:.4f}**")

anova_store_sig = anova_table.loc["C(store_name)", "PR(>F)"] < ALPHA
kw_sig = kw_p < ALPHA
if anova_store_sig == kw_sig:
    st.write(
        "The Kruskal–Wallis test agrees with the ANOVA store result, so the conclusion does not "
        "depend on the ANOVA's assumptions."
    )
else:
    st.warning(
        "The Kruskal–Wallis test disagrees with the ANOVA store result, so the store conclusion "
        "should be treated with caution."
    )

#Machine learning results

#You must implement:

#One baseline machine learning model (e.g., Logistic Regression, Decision Tree, Linear Regression)
#One more advanced model (e.g., Random Forest, XGBoost, LightGBM, Neural Networks)

#Visualizations

#You must present multiple informative figures:
#Appropriate chart selection
#Clear labels and captions
#Interpretation of every figure
#Visualizations should support the project’s conclusions rather than simply displaying data.

st.write("## FIGURES")

BLUE = "#257de0"
RED = "#ec4647"
GRAY = "#8a8a8a"
TEXT = "#191919"

# Folder to save every figure as a PNG for the report
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)


def style(ax, grid_axis="x"):
    """Clean, consistent look for every figure."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors="#444444", labelsize=9)
    ax.grid(axis=grid_axis, color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)


def show(fig, filename):
    """Display in Streamlit, save to the figures folder, and free the memory."""
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=200, bbox_inches="tight")
    st.pyplot(fig)
    plt.close(fig)

fig_data = known.copy()
fig_data["price_index_row"] = (
    fig_data["unit_price"] / fig_data.groupby("product_name")["unit_price"].transform("median")
)

st.write("### Figure 1: Products are spread evenly across all aisles")
aisle_counts = pd.crosstab(df["product_name"], df["aisle"])

fig, ax = plt.subplots(figsize=(10, 7))
im = ax.imshow(aisle_counts.values, cmap="Blues", aspect="auto")
ax.set_xticks(range(len(aisle_counts.columns)), aisle_counts.columns, rotation=40, ha="right")
ax.set_yticks(range(len(aisle_counts.index)), aisle_counts.index)
ax.set_xlabel("Aisle (original column)")
ax.set_ylabel("Product")
ax.set_title("Rows per product in each aisle", loc="left", fontsize=12, color=TEXT)
for spine in ax.spines.values():
    spine.set_visible(False)
fig.colorbar(im, ax=ax, label="Rows", shrink=0.8)
show(fig, "fig1_aisle_check.png")

st.caption(
    "Figure 1. Number of rows for each product in each aisle of the original data. "
    "Darker cells mean more rows."
)
max_share = (aisle_counts.max(axis=1) / aisle_counts.sum(axis=1)).max()
st.write(
    f"**Interpretation:** If each product belonged to one aisle, every row would have one dark cell "
    f"and the rest empty. Instead every product appears in every aisle, and no product has more than "
    f"{max_share:.0%} of its rows in a single aisle. This shows the aisle column is random, which "
    "is why the analysis uses product-based categories instead."
)

st.write("### Figure 2: How much does the price of each product vary?")
product_order = (
    fig_data.groupby("product_name")["unit_price"].median().sort_values().index.tolist()
)

fig, ax = plt.subplots(figsize=(10, 7))
ax.boxplot(
    [fig_data.loc[fig_data["product_name"] == p, "unit_price"] for p in product_order],
    orientation="horizontal",
    tick_labels=product_order,
    patch_artist=True,
    widths=0.6,
    boxprops=dict(facecolor=BLUE, edgecolor=BLUE),
    medianprops=dict(color="white", linewidth=2),
    whiskerprops=dict(color=BLUE),
    capprops=dict(color=BLUE),
    flierprops=dict(marker="o", markersize=4, markerfacecolor=BLUE, markeredgecolor="white"),
)
ax.set_xlabel("Unit price ($)")
ax.set_ylabel("Product")
ax.set_title("Unit price distribution by product", loc="left", fontsize=12, color=TEXT)
style(ax, grid_axis="x")
show(fig, "fig2_price_spread.png")

st.caption(
    "Figure 2. Distribution of unit prices for each product across all stores. "
    "The box covers the middle 50% of prices, the white line is the median, "
    "and the whiskers show the typical range. Products are sorted by median price."
)
spread = fig_data.groupby("product_name")["unit_price"].agg(lambda s: s.quantile(0.75) - s.quantile(0.25))
st.write(
    f"**Interpretation:** The middle 50% of prices for a single product spans between "
    f"${spread.min():.2f} and ${spread.max():.2f}, depending on the product. "
    "When the boxes overlap heavily and are wide, the same product is sold at very different prices, "
    "even before comparing stores. This large variation within each product is the background noise "
    "that any store difference has to stand out from."
)

st.write("### Figure 3: Is any store more expensive than typical?")
store_ci = (
    fig_data.groupby("store_name")["price_index_row"]
    .agg(mean="mean", sd="std", n="count")
    .sort_values("mean")                      
    .reset_index()
)
store_ci["low"] = store_ci["mean"] - 1.96 * store_ci["sd"] / store_ci["n"] ** 0.5
store_ci["high"] = store_ci["mean"] + 1.96 * store_ci["sd"] / store_ci["n"] ** 0.5
store_ci["position"] = store_ci.apply(
    lambda r: "Above typical" if r["low"] > 1 else ("Below typical" if r["high"] < 1 else "Not different"),
    axis=1,
)
colors = {"Below typical": BLUE, "Not different": GRAY, "Above typical": RED}

fig, ax = plt.subplots(figsize=(10, 5))
y = range(len(store_ci))
ax.hlines(y, store_ci["low"], store_ci["high"], color=GRAY, linewidth=2)
for label, color in colors.items():
    mask = store_ci["position"] == label
    if mask.any():
        ax.scatter(store_ci.loc[mask, "mean"], [i for i, m in zip(y, mask) if m],
                   s=80, color=color, zorder=3, label=label, edgecolor="white", linewidth=1.5)
ax.axvline(1, color=GRAY, linestyle="--", linewidth=1)
ax.set_yticks(list(y), store_ci["store_name"])
ax.set_xlabel("Average price index (1 = typical price)")
ax.set_title("Average price index by store, with 95% confidence intervals",
             loc="left", fontsize=12, color=TEXT)
ax.legend(title="Compared with typical", frameon=False, loc="upper left",
          bbox_to_anchor=(1.01, 1), fontsize=9)
style(ax, grid_axis="x")
show(fig, "fig3_store_price_index.png")

st.caption(
    "Figure 3. Average price index for each store, with 95% confidence intervals. "
    "The price index divides each price by that product's typical (median) price, "
    "so stores are compared on the same products. The dashed line at 1 is the typical price. "
    "Stores are sorted from most expensive (top) to cheapest (bottom)."
)
store_order = store_ci["store_name"].tolist()[::-1] 
above = store_ci.loc[store_ci["position"] == "Above typical", "store_name"].tolist()
below = store_ci.loc[store_ci["position"] == "Below typical", "store_name"].tolist()
if not above and not below:
    st.write(
        "**Interpretation:** Every store's confidence interval crosses the dashed line at 1, so no "
        "store is clearly more or less expensive than typical. This supports the statistical tests: "
        "the differences between stores are within what random variation would produce."
    )
else:
    parts = []
    if above:
        parts.append(f"clearly more expensive than typical: {', '.join(above)}")
    if below:
        parts.append(f"clearly cheaper than typical: {', '.join(below)}")
    st.write(
        "**Interpretation:** Stores whose interval does not cross the dashed line differ from the "
        f"typical price. These are {'; '.join(parts)}. The remaining stores are not clearly different."
    )

st.write("### Figure 4: Is a store expensive in every category, or only some?")
heat = fig_data.pivot_table(
    index="store_name", columns="category", values="price_index_row", aggfunc="mean"
)
heat = heat.loc[store_order]   
limit = max(abs(heat.values - 1).max(), 0.01)
diverging = LinearSegmentedColormap.from_list("blue_gray_red", [BLUE, "#efefef", RED])

fig, ax = plt.subplots(figsize=(10, 6))
im = ax.imshow(heat.values, cmap=diverging, vmin=1 - limit, vmax=1 + limit, aspect="auto")
ax.set_xticks(range(len(heat.columns)), heat.columns)
ax.set_yticks(range(len(heat.index)), heat.index)
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        ax.text(j, i, f"{heat.values[i, j]:.2f}", ha="center", va="center", fontsize=10, color=TEXT)
ax.set_xlabel("Category")
ax.set_title("Average price index by store and category", loc="left", fontsize=12, color=TEXT)
for spine in ax.spines.values():
    spine.set_visible(False)
fig.colorbar(im, ax=ax, label="Price index (1 = typical)", shrink=0.8)
show(fig, "fig4_store_category_heatmap.png")

st.caption(
    "Figure 4. Average price index for each store in each category. Blue is cheaper than typical, "
    "red is more expensive, and white is close to typical. Stores are sorted from most expensive "
    "(top) to cheapest (bottom) overall."
)
n_categories = heat.shape[1]
always_above = heat.index[(heat > 1).all(axis=1)].tolist()
st.write(
    "**Interpretation:** A consistently expensive store would show red in every cell of its row. "
    + (f"{', '.join(always_above)} is above typical in all {n_categories} categories. "
       if always_above else f"No store is above typical in all {n_categories} categories. ")
    + "Where a row mixes red and blue, that store is expensive in some categories but cheap in others, "
    "which means its overall ranking hides differences between categories."
)

st.write("### Figure 5: In which categories do stores differ most?")
gap_data = (heat.max() - heat.min()).sort_values()   # largest gap at the top of the plot

fig, ax = plt.subplots(figsize=(10, 3.5))
bars = ax.barh(gap_data.index, gap_data.values, color=BLUE, height=0.55)
ax.bar_label(bars, labels=[f"{v:.2f}" for v in gap_data.values], padding=4, fontsize=9, color=TEXT)
ax.set_xlabel("Gap between most and least expensive store (price index)")
ax.set_title("Price gap between stores, by category", loc="left", fontsize=12, color=TEXT)
style(ax, grid_axis="x")
show(fig, "fig5_category_gap.png")

st.caption(
    "Figure 5. For each category, the difference between the most expensive and the cheapest store's "
    "average price index. A gap of 0.10 means the most expensive store charges about 10% more, "
    "relative to typical prices, than the cheapest store."
)
st.write(
    f"**Interpretation:** Stores differ most in {gap_data.index[-1]} (gap {gap_data.iloc[-1]:.2f}) "
    f"and least in {gap_data.index[0]} (gap {gap_data.iloc[0]:.2f}). Read this together with the "
    "store × category result from the two-way ANOVA: the gaps only show a real category effect if "
    "that interaction was statistically significant."
)


#Final Conclusions
