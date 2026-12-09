## 2. Data Cleaning Methodology

To begin this project, we needed to clean the provided data in preparation for constructing features. During data cleaning, we had to deal with parsing the trade, bid, and ask blocks, combining the blocks for each asset, and handling missing data. We completed the following data-cleaning procedure, outlined (and steps taken/modified from the provided instruction) in the provided PDF:

### 2.1 Parse Trade, Bid, Ask Blocks
We loaded each stock's CSV into Python and configured the headings/data ranges.

### 2.2 Attaching Asset Name & Converting Timestamps
We added the asset name in a dictionary to keep the process repeatable, and then added the completed dataset to the dictionary at the end. The timestamps already appeared to be in ET (we assume for NYC trading), but we localized them with a timezone-localizing method in Python for Eastern Time. We also filled in an entire minute timeline for each trading day to standardize all days used, and while this may cause shortened days (such as some holidays on the exchange) to be erroneously extended, but we reasonably suspect this occurrence is rare, and we deem it to be a reasonable tradeoff for standardization across assets.

### 2.3 Merged Trade, Bid, & Ask Blocks
We merged the trade block, the bid block, and the ask block by timestamp so each datetime (date, hour, and minute) has a row of entries for each trade, bid, and ask (if present).

### 2.4 Remove Duplicates & Missing Values
First, we were able (with guidance from AI) to reindex so each minute is accounted for in the trade dataset, and since we used a join on the trade dataset index, each minute is accounted for (which is then filtered by trading hours). We learned from AI that reindex doesn't support duplicates, so there are no duplicate entries guaranteed using that join schema. Then for missing values, we interacted with AI to learn about the mechanics of lookahead bias and the chance of lookahead bias using linear interpolation. To avoid lookahead bias, we used forward filling of observations, which worked apart from about 1–3 observations due to them being the first observation of the time series, which is trivial. For these last few exceptions, we left them as NaN (since it seemed to be only 1–2 minutes each). Specifically, with AI support, we made sure to forward fill features for pricing but set activity to 0 instead of filling, to not give a false impression of trading activity. We also added indicators to show when we filled values (trade or bid-ask).

### 2.5 Verify Bids <= Ask
We added a boolean column to check that each minute has a bid close not greater than the ask close, so bids are not larger than asks. We ran a check and noticed that the bids only exceeded asks for an extremely small proportion of the dataset, which is neither systematic (which is instructed to be checked by the project instructions), and therefore not likely problematic for our research. We believe that sometimes these blips can happen, but due to the incredibly sparse nature of the incidents, these are not clipped, since our goal is only to verify that there are not systematic violations in the dataset (as mentioned before, which is instructed to be checked by the project instructions), which there appears not to be.

### 2.6 Construct Return Predictor
We used Pandas' percentage change method and the log to find the log price changes for 1, 5, 15, and 30 minutes (unadjusted for lookahead bias, to be completed when designing predictors). With AI assistance, we changed the returns to avoid jumping between sessions, etc.

### 2.7 Remove Forward Observations
We defer to the predictor construction for adjusting the shift so there is no lookahead bias in the returns.

### 2.8 Data Pipeline To Feature Engineering
After systematically cleaning the data, we moved the clean dataset into the feature engineering stage, where we started to examine the dataset with finer detail and apply feature engineering methods to produce quality data for use in our models. We may omit any sort of data information in this initial data cleaning methodology to keep our basic data-cleaning procedure and explanations simple. With the majority of important engineering work done carefully in the subsequent section, we now move to construct features for our models.
