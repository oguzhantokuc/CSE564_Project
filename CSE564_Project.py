# --- Code cell 1 ---
import numpy as np
import matplotlib.pyplot as plt
import statistics # for median
import math # for log
import cv2
from skimage.io import imsave, imread

from skimage.transform import (hough_line, hough_line_peaks)
from glob import glob


# --- Code cell 2 ---
def imageLoad(path,plot=1):
    image = imread(path)
    
    image = cv2.resize(image, (1900, 1200))
    
    original = np.copy(image)
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    if plot==1:
        plt.figure()
        plt.imshow(original)
        plt.title("Original")

        plt.figure()
        plt.imshow(gray, cmap="gray")
        plt.title("Gray")
        plt.show()
        plt.close('all')
    
    
    return gray, original

# --- Code cell 3 ---
def histogramEqu(img,plot=1):
    histogram_equ = cv2.equalizeHist(img)
    
    if plot==1:
        plt.figure()
        plt.title("Histogram Equ")
        plt.imshow(histogram_equ, cmap="gray")
        plt.show()
        plt.close('all')
    
    return histogram_equ

# --- Code cell 4 ---
def gaussianBlur(img, n = 7,plot=1):
    gblur = cv2.GaussianBlur(img, (n, n), 0)
    
    if plot==1:
        plt.figure()
        plt.title("Gaussian Blur")
        plt.imshow(gblur, cmap="gray")
        plt.show()
        plt.close('all')

    return gblur

# --- Code cell 5 ---
def medianBlur(img, n = 7,plot=1):
    median = cv2.medianBlur(img, n)
    
    if plot==1:
        plt.figure()
        plt.title("Median Blur")
        plt.imshow(median, cmap="gray")
        plt.show()
        plt.close('all')
    
    return median

# --- Code cell 6 ---
def canny(img,plot=1):
    canny = cv2.Canny(img,100,200,apertureSize=3)
    
    if plot==1:
        plt.figure()
        plt.imshow(canny,cmap="gray")
        plt.title("Canny")
        plt.show()
        plt.close('all')
    
    return canny

# --- Code cell 7 ---
def edgeDetect(img,kernel = np.ones((2,2), np.uint8),plot=1):
    
    dilation = cv2.dilate(img, kernel, iterations=1)
    erosion = cv2.erode(img, kernel, iterations=1)
    edge = dilation - erosion
    
    if plot==1:
        plt.figure()
        plt.imshow(edge,cmap="gray")
        plt.title("Edges")
        plt.show()
        plt.close('all')
    
    return edge

# --- Code cell 8 ---
def dilation(img, kernel = np.ones((5,5), np.uint8),plot=1):
    dilation = cv2.dilate(img, kernel, iterations=1)
    if plot==1:
        plt.figure()
        plt.imshow(dilation, cmap="gray")
        plt.title("Dilation")
        plt.show()
        plt.close('all')
    
    return dilation

# --- Code cell 9 ---
def erosion(img, kernel = np.ones((5,5), np.uint8),plot=1):
    erosion = cv2.erode(img, kernel, iterations=1)

    if plot==1:
        plt.figure()
        plt.imshow(erosion, cmap="gray")
        plt.title("Erosion")
        plt.show()
        plt.close('all')
    
    return erosion

# --- Code cell 10 ---
def closing(img, kernel = np.ones((5,5), np.uint8), plot=1):
    closing = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
    
    if plot==1:
        plt.figure()
        plt.imshow(closing, cmap="gray")
        plt.title("Closing")
        plt.show()
        plt.close('all')
    
    return closing

# --- Code cell 11 ---
def opening(img, kernel = np.ones((5,5), np.uint8), plot=1):
    opening = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
    
    if plot==1:
        plt.figure()
        plt.imshow(opening, cmap="gray")
        plt.title("Opening")
        plt.show()
        plt.close('all')
    
    return opening

# --- Code cell 12 ---
def threshold(img, n, plot=1):
    ret, threshold = cv2.threshold(img, n, 255, cv2.THRESH_BINARY)
    #ret, threshold = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    #ret, threshold = cv2.threshold(img, n, 255, cv2.THRESH_TRUNC)
    #threshold = cv2.adaptiveThreshold(img,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,101,10)
    if plot==1:
        plt.figure()
        plt.title("Threshold")
        plt.imshow(threshold, cmap="gray")
        plt.show()
        plt.close('all')
    
    return threshold

# --- Code cell 13 ---
def houghLine(image, original, plot=1):
    hough = original.copy()
    lines = cv2.HoughLinesP(image, 1, np.pi/180, 100, 5)
    houghLines = np.zeros((len(hough),len(hough[0])))
    
    min_m = 0.35 # min eğim - 0.35
    max_m = 15 # max eğim
    m = np.zeros(5)

    i = 0
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 - x1 == 0:
            continue
        m[i] = (y2 - y1) / (x2 - x1)
        if (abs(m[i]) < max_m) and (abs(m[i]) > min_m):
            cv2.line(hough, (x1,y1), (x2,y2), (255, 0,255), 3)
            cv2.line(houghLines, (x1,y1), (x2,y2), (255), 1)
    
    hough = np.uint8(hough)
    houghLines = np.uint8(houghLines)
    
    if plot==1:
        plt.figure()
        plt.title("Hough Line Detection /w original image")
        plt.imshow(hough)
        plt.show()

        plt.figure()
        plt.title("Hough Line Detection")
        plt.imshow(houghLines, cmap = "gray")    
        plt.show()
        plt.close('all')
    
    return hough, houghLines

# --- Code cell 14 ---
def connectedComponent(img, plot=1):
    totalLabels, labels, stats, centroids = cv2.connectedComponentsWithStats((img), 8, cv2.CV_32S)

    lines = []
    areaArray = stats[:,cv2.CC_STAT_AREA]
    maxArea = max(areaArray)
    for i in range(totalLabels):
        area = areaArray[i]
        if (area > 200) and (area != maxArea):
            lines.append(i)

    for i in range(len(labels)):
        for j in range(len(labels[0])):
            if labels[i,j] in lines:
                labels[i,j] = 255
            else:
                labels[i,j] = 0

    if plot==1:
        plt.figure()
        plt.imshow(labels,cmap = "gray")
        plt.title("FINAL - Connected Component Analysis")
        plt.show()
        plt.close('all')
    
    return labels

# --- Code cell 15 ---
def laneSegmentation(f_name,plot):
    path = f_name
    gray, original = imageLoad(f_name, plot=plot) 
    img = gray
    
    img = gaussianBlur(img, plot=plot)
    
    img = threshold(img, 160, plot=plot)
    
    img = medianBlur(img, plot=plot)

    img = edgeDetect(img, plot=plot)
    
    img = dilation(img, np.ones((3,5), np.uint8), plot=plot)
    
    img = opening(img, np.ones((4,1), np.uint8), plot=plot)

    hough, houghLines = houghLine(img, original, plot=plot)
        
    img = connectedComponent(houghLines, plot=plot)
    
    if plot==0:
        plot=1
    else:
        plot=0
    
    if plot==1:
        plt.figure()
        plt.imshow(original)
        plt.title("Road")
        plt.show()
        plt.figure()
        plt.imshow(img, cmap="gray")
        plt.title("Lanes")
        plt.show()
        plt.close('all')
        
    return houghLines

# --- Code cell 16 ---
# Bütün aşamalarıyla seçili resim için işlem yap
train_path = sorted(glob('resimler/*'))
print(train_path)
img_id = 2
lines = laneSegmentation(train_path[img_id], plot=1)

# --- Code cell 17 ---
# Bütün resimlerin sadece giriş, Hough çizgi tespiti ve final resmini ekrana bastırır
train_path = sorted(glob('resimler/*'))
print(train_path)

# for i in range(len(train_path)):
#     laneSegmentation(train_path[i], plot=0)
