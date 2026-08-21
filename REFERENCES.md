# References and related work

## Core method

Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2021). Temporal Fusion
Transformers for interpretable multi-horizon time series forecasting.
*International Journal of Forecasting, 37*(4), 1748–1764.
https://doi.org/10.1016/j.ijforecast.2021.03.012

> The architecture this project adapts. Its central contribution for our
> purposes is the explicit separation of covariates that are known in advance
> from those that are only observed, together with variable-selection networks
> that expose which inputs the model actually used. Both properties are load
> bearing here: the event calendar is a known-future input, and the variable
> selection weights are what let us claim the model attends to it.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N.,
Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in
Neural Information Processing Systems, 30*, 5998–6008.

> Origin of the self-attention mechanism the TFT's temporal layer is built on.

## Competing neural forecasters (why the TFT and not these)

Salinas, D., Flunkert, V., Gasthaus, J., & Januschowski, T. (2020). DeepAR:
Probabilistic forecasting with autoregressive recurrent networks.
*International Journal of Forecasting, 36*(3), 1181–1191.
https://doi.org/10.1016/j.ijforecast.2019.07.001

> The standard probabilistic RNN benchmark. DeepAR accepts covariates but
> gives no native account of which ones drive a prediction, so it cannot
> support the event-attribution claim in our problem statement.

Oreshkin, B. N., Carpov, D., Chapados, N., & Bengio, Y. (2020). N-BEATS: Neural
basis expansion analysis for interpretable time series forecasting.
*International Conference on Learning Representations (ICLR)*.

> A strong pure-univariate architecture. Its exclusion of exogenous covariates
> is precisely the limitation our problem statement targets.

Zhou, H., Zhang, S., Peng, J., Zhang, S., Li, J., Xiong, H., & Zhang, W.
(2021). Informer: Beyond efficient transformer for long sequence time-series
forecasting. *Proceedings of the AAAI Conference on Artificial Intelligence,
35*(12), 11106–11115.

> Efficiency-oriented transformer for long horizons. Our 7-day horizon is short
> enough that its sparse-attention advantages do not apply.

## Classical baselines

Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and
practice* (3rd ed.). OTexts. https://otexts.com/fpp3/

> Source for the seasonal naive and Holt-Winters formulations used as
> baselines, and for the rolling-origin evaluation protocol.

Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015). *Time
series analysis: Forecasting and control* (5th ed.). Wiley.

> SARIMA specification underlying the `SARIMA(1,0,1)(1,0,1,7)` baseline.

## Probabilistic evaluation

Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica, 46*(1),
33–50.

> Origin of the quantile (pinball) loss used both as the TFT's training
> objective and as our probabilistic scoring metric.

Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules,
prediction, and estimation. *Journal of the American Statistical Association,
102*(477), 359–378.

> Justifies scoring interval forecasts with a proper scoring rule rather than
> point-error metrics alone, and motivates reporting empirical coverage
> alongside pinball loss.

## Crime and public-safety demand forecasting

Mohler, G. O., Short, M. B., Brantingham, P. J., Schoenberg, F. P., & Tita,
G. E. (2011). Self-exciting point process modeling of crime. *Journal of the
American Statistical Association, 106*(493), 100–108.

> The dominant statistical approach to crime forecasting. Self-exciting models
> capture contagion from past incidents but, like ARIMA, have no channel for a
> scheduled future event.

Kang, H.-W., & Kang, H.-B. (2017). Prediction of crime occurrence from
multi-modal data using deep learning. *PLOS ONE, 12*(4), e0176244.
https://doi.org/10.1371/journal.pone.0176244

> Precedent for deep learning on multi-modal crime data, including weather.
> Predicts spatial risk rather than a multi-horizon volume trajectory.

Huang, C., Zhang, J., Zheng, Y., & Chawla, N. V. (2018). DeepCrime: Attentive
hierarchical recurrent networks for crime prediction. *Proceedings of the 27th
ACM International Conference on Information and Knowledge Management (CIKM)*,
1423–1432.

> Applies attention to crime prediction, which is the closest prior work to
> ours. It attends over past crime categories rather than over a calendar of
> scheduled future events, which is the gap we address.

Kurland, J., Johnson, S. D., & Tilley, N. (2014). Offenses around stadiums: A
natural experiment on crime attraction and generation. *Journal of Research in
Crime and Delinquency, 51*(1), 5–28.

> Empirical evidence that stadium event days raise local offense counts, which
> is the mechanism our +143% game-day effect measures at College Park.

Ristea, A., Andresen, M. A., & Leitner, M. (2018). Using tweets to understand
changes in the spatial crime distribution for hockey events in Vancouver.
*The Canadian Geographer, 62*(3), 338–351.

> Further event-driven crime displacement evidence, and a caution that event
> effects are concentrated near the venue.

## Software

Beitner, J. (2020). *PyTorch Forecasting: Time series forecasting with PyTorch*
[Computer software]. https://github.com/jdb78/pytorch-forecasting

> Provides the TFT implementation we adapt. Cited per the course policy
> allowing an existing implementation to be followed when credited.

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., …
Chintala, S. (2019). PyTorch: An imperative style, high-performance deep
learning library. *Advances in Neural Information Processing Systems, 32*,
8024–8035.

Seabold, S., & Perktold, J. (2010). statsmodels: Econometric and statistical
modeling with Python. *Proceedings of the 9th Python in Science Conference*,
92–96.

> Source of the Holt-Winters and SARIMAX baseline implementations.

## Data sources

University of Maryland Police Department. (n.d.). *Daily crime and incident
logs*. Retrieved July 24, 2026, from
https://umpd.umd.edu/statistics-reports/daily-crime-and-incident-logs

> Primary data: 15,929 incidents, 2017-01-01 through 2026-07-23.

Wikipedia contributors. (n.d.). *Maryland Terrapins football team* season
articles, 2017–2025. Retrieved July 24, 2026, from
https://en.wikipedia.org/wiki/2017_Maryland_Terrapins_football_team (and the
corresponding pages for 2018–2025).

> Source of the 55 home-game dates forming the event calendar.

University of Maryland Office of the Provost. (n.d.). *Academic calendar*.
Retrieved July 2026, from https://provost.umd.edu/calendar

> Term, break, finals and holiday dates for 2017–2026, transcribed into
> `data/umd_academic_calendar.csv`.

Zippenfenig, P. (2023). *Open-Meteo.com Weather API* [Computer software].
Zenodo. https://doi.org/10.5281/zenodo.7970649

> Daily weather for the College Park Airport (KCGS) coordinates. Substituted
> for NOAA Climate Data Online, which requires a per-user API token that cannot
> be committed to a shared repository; see `src/fetch_weather.py`.

Hersbach, H., Bell, B., Berrisford, P., Hirahara, S., Horányi, A.,
Muñoz-Sabater, J., … Thépaut, J.-N. (2020). The ERA5 global reanalysis.
*Quarterly Journal of the Royal Meteorological Society, 146*(730), 1999–2049.

> The reanalysis product underlying the Open-Meteo historical series.

Prince George's County Police Department. (n.d.). *Open data portal*. Retrieved
July 3, 2026, from
https://www.princegeorgescountymd.gov/departments-offices/police/resources/crime-information/open-data-portal

> Listed in the proposal as a supplementary source. Not used; noted as a
> possible extension for off-campus incidents.
