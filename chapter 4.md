# دليل معالجة الصور وتقسيمها باستخدام OpenCV

## المحتويات
1. [نظرة عامة](#نظرة-عامة)
2. [معالجة الصور](#معالجة-الصور)
3. [تحويلات الصور](#تحويلات-الصور)
4. [تقسيم الصور](#تقسيم-الصور)

---

## نظرة عامة

يغطي هذا الفصل التطبيقات العملية لمعالجة الصور وتقسيمها في تطبيقات الرؤية الحاسوبية. تشمل المواضيع المغطاة:

- **معالجة الصور**: التحويلات، التدوير، تغيير الحجم، التشويش، الشحذ، كشف الحواف، الإخفاء، وتحويل الصور إلى رسومات
- **تقسيم الصور**: تقسيم الصورة إلى مناطق مختلفة، كشف الأشكال (الخطوط، الدوائر)، وتحديد وجود كائنات معينة

جميع التطبيقات موضحة باستخدام **OpenCV** و**Python**.

---

## معالجة الصور

### المفاهيم الأساسية

الصور مخزنة في مصفوفة ثنائية الأبعاد حيث:
- كل خلية تمثل بكسل
- البكسل يخزن قيمة تمثل معلومات عن الصورة
- في الصور الرمادية: القيم بين 0-255

**معالجة الصور** تشير إلى تعديل أو تغيير الصورة لأغراض مختلفة مثل تجميل الصور، إزالة الضوضاء، أو استعادة الصور القديمة.

---

### 1. الوصول إلى البكسلات وتعديلها

#### الوصول إلى بكسل واحد

```python
import numpy
import cv2

# قراءة الصورة
flower_image = cv2.imread("./images/flower_pink.jpg")

# الوصول إلى بكسل معين
pixel = flower_image[200, 250]
print(pixel)  # طباعة قيم RGB

# تغيير لون البكسل إلى الأزرق
flower_image[200, 250] = (255, 0, 0)
```

#### تغيير مجموعة من البكسلات

```python
# تغيير منطقة من البكسلات إلى اللون الأخضر
flower_image[200:250, 200:350] = (0, 255, 0)

cv2.imshow('modified pixel', flower_image)
cv2.waitKey(0)
```

---

### 2. رسم الأشكال الهندسية والنصوص

#### الدوال المتاحة

| الدالة | الوصف | المعاملات الأساسية |
|--------|--------|-------------------|
| `cv2.line()` | رسم خط | كائن الصورة، نقطة البداية، نقطة النهاية، اللون BGR، السُمك |
| `cv2.rectangle()` | رسم مستطيل | كائن الصورة، الزاوية العلوية اليسرى، الزاوية السفلية اليمنى، اللون، السُمك |
| `cv2.circle()` | رسم دائرة | كائن الصورة، إحداثيات المركز، نصف القطر، اللون، السُمك |
| `cv2.ellipse()` | رسم قطع ناقص | كائن الصورة، المركز، أطوال المحاور، زاوية الدوران، اللون، السُمك |
| `cv2.polyline()` | رسم مضلع | كائن الصورة، مصفوفة الإحداثيات، مغلق؟، اللون، السُمك |
| `cv2.putText()` | كتابة نص | الصورة، النص، نقطة البداية، الخط، حجم الخط، اللون، السُمك |

#### مثال عملي

```python
import numpy
import cv2

flower_image = cv2.imread("./images/flower_pink.jpg")

# رسم خط أزرق
cv2.line(flower_image, (25,21), (100,100), (255,0,0), 5)

# رسم مستطيل أخضر
cv2.rectangle(flower_image, (25,21), (200,200), (0,255,0), 2)

# رسم دائرة حمراء مملوءة
cv2.circle(flower_image, (50,50), 50, (0,0,255), -1)

cv2.imshow("Geometry", flower_image)
cv2.waitKey(0)
```

---

### 3. تصفية الصور (Image Filtering)

#### إزالة ضوضاء "الملح والفلفل"

استخدام **المرشح الوسيط (Median Filter)** لإزالة الضوضاء:

```python
import numpy
import cv2

image = cv2.imread("./images/input1.jpg")

# استخدام kernel بحجم 3x3
noisereduced_version = cv2.medianBlur(image, 3)

cv2.imshow("Original", image)
cv2.imshow("Corrected", noisereduced_version)
cv2.waitKey(0)
```

**كيف يعمل؟**
- يأخذ مصفوفة 3×3 حول كل بكسل
- يرتب القيم تصاعدياً ويأخذ القيمة الوسطى
- يستبدل قيمة البكسل بالقيمة الوسطى
- كلما زاد حجم الـ kernel، قلت الضوضاء وزاد التشويش

**مرشحات أخرى متاحة:**
- Bilateral Filter
- Box Filter
- Gaussian Blur Filter

---

## تحويلات الصور

### أنواع التحويلات

#### 1. التحويلات التآلفية (Affine Transformations)
تحافظ على التوازي وتشمل:
- **الإزاحة (Translation)**
- **الدوران (Rotation)**
- **تغيير الحجم (Scaling)**

تستخدم الدالة: `cv2.warpAffine()`

#### 2. التحويلات غير التآلفية (Non-Affine/Projective Transformations)
لا تحافظ على التوازي أو الطول أو الزاوية.

---

### 1. الإزاحة (Translation)

**مصفوفة التحويل:**
```
[1  0  tx]
[0  1  ty]
```
حيث `tx` الإزاحة في اتجاه x، و`ty` في اتجاه y.

```python
import cv2
import numpy as np

image = cv2.imread('./images/pup.jpg')
num_rows, num_cols = image.shape[:2]

# مصفوفة الإزاحة: 70 بكسل في x، 110 بكسل في y
translation_matrix = np.float32([[1, 0, 70], [0, 1, 110]])

image_translation = cv2.warpAffine(image, translation_matrix, (num_cols, num_rows))

cv2.imshow('Translation', image_translation)
cv2.waitKey()
```

---

### 2. الدوران (Rotation)

**مصفوفة التحويل:**
```
[cos(θ)  -sin(θ)]
[sin(θ)   cos(θ)]
```

```python
import cv2
import numpy as np

img = cv2.imread('images/pup.jpg')
num_rows, num_cols = img.shape[:2]

# توسيع الإطار لتجنب قص الصورة
translation_matrix = np.float32([[1, 0, int(0.5*num_cols)], 
                                  [0, 1, int(0.5*num_rows)]])

img_translation = cv2.warpAffine(img, translation_matrix, (2*num_cols, 2*num_rows))

# دوران بزاوية 30 درجة
rotation_matrix = cv2.getRotationMatrix2D((num_cols, num_rows), 30, 1)

img_rotation = cv2.warpAffine(img_translation, rotation_matrix, (2*num_cols, 2*num_rows))

cv2.imshow('Rotation', img_rotation)
cv2.waitKey()
```

---

### 3. تغيير حجم الصورة (Image Scaling)

**طرق الاستيفاء (Interpolation):**
- **Linear Interpolation**: للتكبير - سريعة ونوعية جيدة
- **Cubic Interpolation**: للتكبير - أبطأ ولكن نوعية أعلى
- **Area-based Interpolation**: للتصغير - الأفضل للتصغير

```python
import cv2
import numpy as np

img = cv2.imread('images/pup.jpg')

# تكبير باستخدام Linear Interpolation
img_scaled = cv2.resize(img, None, fx=1.2, fy=1.2, 
                        interpolation=cv2.INTER_LINEAR)
cv2.imshow('Scaling - Linear', img_scaled)

# تكبير باستخدام Cubic Interpolation
img_scaled = cv2.resize(img, None, fx=1.2, fy=1.2, 
                        interpolation=cv2.INTER_CUBIC)
cv2.imshow('Scaling - Cubic', img_scaled)

# تغيير إلى حجم محدد
img_scaled = cv2.resize(img, (450, 400), 
                        interpolation=cv2.INTER_AREA)
cv2.imshow('Scaling - Skewed Size', img_scaled)

cv2.waitKey()
```

---

### 4. كشف الحواف (Edge Detection)

**خوارزميات متاحة:**
- Sobel
- Laplacian
- **Canny** (الأكثر استخداماً)

```python
import cv2
import numpy as np

image = cv2.imread('./images/dolphin.jpg')
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# تحديد نطاق الألوان
lower_red = np.array([30, 150, 50])
upper_red = np.array([255, 255, 180])

mask = cv2.inRange(hsv, lower_red, upper_red)
res = cv2.bitwise_and(image, image, mask=mask)

cv2.imshow('Original', image)

# كشف الحواف باستخدام Canny
edges = cv2.Canny(image, 100, 200)
cv2.imshow('Edges', edges)

cv2.waitKey(0)
cv2.destroyAllWindows()
```

---

## تقسيم الصور

### المفاهيم الأساسية

**الكونتورات (Contours)** هي حدود تربط النقاط المتجاورة ذات الكثافة أو اللون المتشابه. تساعد في:
- إيجاد الكائنات
- فصل كائن عن آخر
- فهم المشهد الكامل

---

### 1. رسم الكونتورات

#### خطوات التنفيذ

```python
import cv2
import numpy as np

# الخطوة 1: تحميل الصورة
image = cv2.imread('./images/shapes.png')

# الخطوة 2: تحويل إلى رمادي
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# الخطوة 3: كشف الحواف
edges = cv2.Canny(gray, 100, 200)

# الخطوة 4: إيجاد الكونتورات
contours, hierarchy = cv2.findContours(edges, cv2.RETR_TREE, 
                                       cv2.CHAIN_APPROX_SIMPLE)
print(f"عدد الكونتورات: {len(contours)}")

# الخطوة 5: رسم الكونتورات
cv2.drawContours(image, contours, -1, (0, 255, 0), 3)

cv2.imshow('Contours', image)
cv2.waitKey(0)
```

---

### 2. كشف الخطوط (Line Detection)

**استخدام Hough Lines** - تمثيل الخط: `ρ = x cos θ + y sin θ`

```python
import cv2
import numpy as np

# الخطوة 1: تحميل وتحويل الصورة
image = cv2.imread('./images/chess.jpg')
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 50, 150, apertureSize=3)

# الخطوة 2: تطبيق Hough Lines
lines = cv2.HoughLines(edges, 1, np.pi/180, 200)

# الخطوة 3: رسم الخطوط
if lines is not None:
    for line in lines:
        rho, theta = line[0]
        a = np.cos(theta)
        b = np.sin(theta)
        x0 = a * rho
        y0 = b * rho
        x1 = int(x0 + 1000 * (-b))
        y1 = int(y0 + 1000 * (a))
        x2 = int(x0 - 1000 * (-b))
        y2 = int(y0 - 1000 * (a))
        cv2.line(image, (x1, y1), (x2, y2), (0, 0, 255), 2)

# الخطوة 4: عرض النتيجة
cv2.imshow('Lines', image)
cv2.waitKey(0)
```

**التطبيقات:**
- كشف المسارات للسيارات ذاتية القيادة
- رسم الشبكات على رقعة الشطرنج

---

### 3. كشف الدوائر (Circle Detection)

**استخدام Hough Circles**

```python
import cv2
import numpy as np
import cv2.cv as cv

# تحميل الصورة وتحويلها
image = cv2.imread('images/bottlecaps.jpg')
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# تطبيق Median Blur
blur = cv2.medianBlur(gray, 5)

# كشف الدوائر
circles = cv2.HoughCircles(blur, cv.CV_HOUGH_GRADIENT, 1.5, 10)
circles = np.uint16(np.around(circles))

# رسم الدوائر
for i in circles[0, :]:
    # رسم الدائرة الخارجية
    cv2.circle(image, (i[0], i[1]), i[2], (255, 0, 0), 2)
    
    # رسم المركز
    cv2.circle(image, (i[0], i[1]), 2, (0, 255, 0), 5)

cv2.imshow('detected circles', image)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

---

## الخلاصة

في هذا الدليل، تعلمت:

### معالجة الصور
- ✅ الوصول إلى البكسلات وتعديلها
- ✅ رسم الأشكال الهندسية والنصوص
- ✅ تصفية الصور وإزالة الضوضاء
- ✅ التحويلات (الإزاحة، الدوران، تغيير الحجم)
- ✅ كشف الحواف

### تقسيم الصور
- ✅ رسم الكونتورات
- ✅ كشف الخطوط
- ✅ كشف الدوائر

---

## المراجع والموارد

- [OpenCV Documentation](https://docs.opencv.org/)
- [Edge Detection Algorithms Comparison](https://www.rroij.com/open-access/performance-analysis-of-canny-and-sobel-edgedetection-algorithms-in-image-mining.php?aid=43752)

---

## الفصل القادم

الفصل التالي سيغطي **كشف الكائنات (Object Detection)** مع دليل تفصيلي لتنفيذها باستخدام دوال OpenCV Python المدمجة.