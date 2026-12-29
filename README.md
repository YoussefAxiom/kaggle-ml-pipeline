# Kaggle ML — from a mean baseline to a decision stump

## English

**Course:** Kaggle Learn: Intro to Machine Learning and Intermediate Machine Learning (both completed).

**What was built:** The two courses' pipeline in plain Python: mean absolute error, the training-mean baseline, a deterministic train/validation split, a one-feature decision stump trained by searching split points, mean imputation for missing values and one-hot encoding for categorical columns.

**How to run it:**
```bash
python3 -m unittest -v
```

**What was tested:** 8 unit tests including a stump that provably beats the baseline on separable data, split disjointness, imputation and encoding. All passing.

## العربية

**الكورس:** Kaggle Learn: Intro to Machine Learning وIntermediate Machine Learning (الاتنين مكتملين).

**اللي اتبني:** خط المعالجة اللي الكورسين بيشرحوه ببايثون صريحة: MAE، خط الأساس بمتوسط التدريب، تقسيم train/validation ثابت، شجرة قرار بعمق واحد بتدور على نقطة التقسيم، تعويض القيم الناقصة بالمتوسط، وone-hot للفئات.

**طريقة التشغيل:**
```bash
شغّل python3 -m unittest -v
```

**اللي اتجرب:** ٨ اختبارات، منها إن الشجرة بتتغلب على خط الأساس في بيانات قابلة للفصل. كلها ناجحة.
