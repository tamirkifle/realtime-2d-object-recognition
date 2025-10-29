/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Feature extraction for region-based object recognition.
 * Computes translation, scale, and rotation invariant features using
 * central moments and shape descriptors.
 */

 #ifndef FEATURES_H
 #define FEATURES_H
 
 #include <opencv2/opencv.hpp>
 #include <vector>
 
 struct FeatureVector {
   double percent_filled;
   double aspect_ratio;
   double hu_moment_1;
   double hu_moment_2;
   double hu_moment_3;
   double compactness;
   double extent;
 };
 
 /**
  * Computes central moments for a region
  * @param src Binary image with single region (CV_8UC1)
  * @param region_label Label of the region to analyze
  * @param labels Label map (CV_32S)
  * @return cv::Moments structure with computed moments
  */
 cv::Moments computeCentralMoments(cv::Mat &labels, int region_label);
 
 /**
  * Computes the angle of the axis of least central moment
  * @param moments Moments structure from computeCentralMoments
  * @return Angle in radians (positive = counterclockwise from x-axis)
  */
 double computeOrientationAngle(cv::Moments &moments);
 
/**
  * Computes the oriented bounding box for a region using moment-based angle
  * Rotates all region pixels by -angle and finds axis-aligned bounding box
  * @param labels Label map (CV_32S)
  * @param region_label Label of the region
  * @param centroid Region centroid
  * @param angle Orientation angle in radians (from computeOrientationAngle)
  * @return RotatedRect representing the oriented bounding box aligned with moment axis
  */
  cv::RotatedRect computeOrientedBoundingBox(cv::Mat &labels, int region_label,
    const cv::Point &centroid, double angle);
 
 /**
  * Computes percent filled (region area / oriented bounding box area)
  * @param region_area Area of the region in pixels
  * @param obb Oriented bounding box
  * @return Percent filled (0.0 to 1.0)
  */
 double computePercentFilled(int region_area, const cv::RotatedRect &obb);
 
 /**
  * Computes aspect ratio (height / width) of oriented bounding box
  * @param obb Oriented bounding box
  * @return Aspect ratio (always >= 1.0, normalized so larger dimension is height)
  */
 double computeAspectRatio(cv::RotatedRect &obb);
 
 /**
  * Computes Hu moments (rotation, scale, translation invariant)
  * @param moments Central moments structure
  * @param hu_moments Output array of 7 Hu moments
  * @return 0 on success
  */
 int computeHuMoments(cv::Moments &moments, double hu_moments[7]);
 
 /**
  * Computes compactness (perimeter^2 / area)
  * Lower values indicate more compact shapes
  * @param labels Label map (CV_32S)
  * @param region_label Label of the region
  * @param area Region area
  * @return Compactness value (normalized)
  */
 double computeCompactness(cv::Mat &labels, int region_label, int area);
 
 /**
  * Computes extent (region area / convex hull area)
  * @param labels Label map (CV_32S)
  * @param region_label Label of the region
  * @param region_area Region area
  * @return Extent value (0.0 to 1.0)
  */
 double computeExtent(cv::Mat &labels, int region_label, int region_area);
 
 /**
  * Extracts complete feature vector for a region
  * @param labels Label map (CV_32S)
  * @param region_label Label of the region
  * @param bbox Axis-aligned bounding box (unused, kept for API compatibility)
  * @param centroid Region centroid
  * @param area Region area
  * @param features Output feature vector
  * @return 0 on success
  */
 int extractFeatures(cv::Mat &labels, int region_label, const cv::Rect &bbox,
                     const cv::Point &centroid, int area, FeatureVector &features);
 
 /**
  * Draws the axis of least central moment on image
  * @param img Image to draw on (CV_8UC3)
  * @param centroid Region centroid
  * @param angle Orientation angle in radians
  * @param length Length of the axis line to draw
  * @param color Line color
  * @param thickness Line thickness
  * @return 0 on success
  */
 int drawOrientationAxis(cv::Mat &img, cv::Point centroid, double angle,
                         int length, cv::Scalar color = cv::Scalar(255, 0, 255),
                         int thickness = 2);
 
 /**
  * Draws the oriented bounding box on image
  * @param img Image to draw on (CV_8UC3)
  * @param obb Oriented bounding box
  * @param color Line color
  * @param thickness Line thickness
  * @return 0 on success
  */
 int drawOrientedBoundingBox(cv::Mat &img, cv::RotatedRect &obb,
                              cv::Scalar color = cv::Scalar(0, 255, 255),
                              int thickness = 2);
 
 /**
  * Draws feature values as text overlay on image
  * @param img Image to draw on (CV_8UC3)
  * @param features Feature vector to display
  * @param position Top-left position for text
  * @return 0 on success
  */
 int drawFeatureText(cv::Mat &img, FeatureVector &features, cv::Point position);
 
 /**
  * Prints feature vector to console
  * @param features Feature vector to print
  * @param label Optional label/name for the object
  * @return 0 on success
  */
 int printFeatureVector(const FeatureVector &features, std::string label = "");
 
 #endif