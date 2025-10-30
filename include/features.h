/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Feature extraction for region-based object recognition.
 * Computes translation, scale, and rotation invariant features using
 * central moments and shape descriptors. All features are designed to
 * remain stable under transformations.
 */

 #ifndef FEATURES_H
 #define FEATURES_H
 
 #include <opencv2/opencv.hpp>
 #include <vector>
 
 /**
  * Structure containing 7 rotation, scale, and translation invariant features.
  */
 struct FeatureVector {
   double percent_filled;    // Object area / oriented bounding box area
   double aspect_ratio;      // Height / width ratio (always >= 1.0)
   double hu_moment_1;       // First Hu moment (scale invariant)
   double hu_moment_2;       // Second Hu moment (scale invariant)
   double hu_moment_3;       // Third Hu moment (scale invariant)
   double compactness;       // Perimeter^2 / (4π * area), normalized
   double extent;            // Object area / convex hull area
 };
 
 /**
  * Computes central moments for a region.
  * Central moments are translation invariant.
  * 
  * @param labels Label map (CV_32S)
  * @param region_label Label of the region to analyze
  * @return cv::Moments structure with computed moments
  */
 cv::Moments computeCentralMoments(cv::Mat &labels, int region_label);
 
 /**
  * Computes the angle of the axis of least central moment.
  * Uses second-order central moments to find principal orientation.
  * Result is rotation invariant (same angle for rotated object).
  * 
  * @param moments Moments structure from computeCentralMoments
  * @return Angle in radians (positive = counterclockwise from x-axis)
  */
 double computeOrientationAngle(cv::Moments &moments);
 
 /**
  * Computes oriented bounding box aligned with principal axis.
  * Rotates all region pixels by negative angle and finds axis-aligned bounds.
  * This gives minimum-area bounding box aligned with object orientation.
  * 
  * @param labels Label map (CV_32S)
  * @param region_label Label of the region
  * @param centroid Region centroid
  * @param angle Orientation angle in radians (from computeOrientationAngle)
  * @return RotatedRect representing oriented bounding box
  */
 cv::RotatedRect computeOrientedBoundingBox(cv::Mat &labels, int region_label,
                                             const cv::Point &centroid, double angle);
 
 /**
  * Computes percent filled (region area / oriented bounding box area).
  * Measures how much of the bounding box is occupied by the object.
  * Invariant to rotation, scale, and translation.
  * 
  * @param region_area Area of the region in pixels
  * @param obb Oriented bounding box
  * @return Percent filled (0.0 to 1.0)
  */
 double computePercentFilled(int region_area, const cv::RotatedRect &obb);
 
 /**
  * Computes aspect ratio (height / width) of oriented bounding box.
  * Normalized so larger dimension is always in numerator (ratio >= 1.0).
  * Invariant to rotation, scale, and translation.
  * 
  * @param obb Oriented bounding box
  * @return Aspect ratio (always >= 1.0)
  */
 double computeAspectRatio(cv::RotatedRect &obb);
 
 /**
  * Computes Hu moments (rotation, scale, translation invariant).
  * Uses normalized central moments to compute 7 Hu moment invariants.
  * These remain constant under all similarity transformations.
  * 
  * @param moments Central moments structure
  * @param hu_moments Output array of 7 Hu moments
  * @return 0 on success
  */
 int computeHuMoments(cv::Moments &moments, double hu_moments[7]);
 
 /**
  * Computes compactness (perimeter^2 / area).
  * Normalized by 4π to make circle have compactness of 1.0.
  * Lower values indicate more compact (circular) shapes.
  * Invariant to rotation, scale, and translation.
  * 
  * @param labels Label map (CV_32S)
  * @param region_label Label of the region
  * @param area Region area
  * @return Compactness value (typically 1.0 to 4.0)
  */
 double computeCompactness(cv::Mat &labels, int region_label, int area);
 
 /**
  * Computes extent (region area / convex hull area).
  * Measures how convex the shape is. 1.0 means perfectly convex.
  * Invariant to rotation, scale, and translation.
  * 
  * @param labels Label map (CV_32S)
  * @param region_label Label of the region
  * @param region_area Region area
  * @return Extent value (0.0 to 1.0)
  */
 double computeExtent(cv::Mat &labels, int region_label, int region_area);
 
 /**
  * Extracts complete 7-feature vector for a region.
  * Combines all invariant features into a single vector suitable for classification.
  * 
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
  * Draws the axis of least central moment on image.
  * Visualizes the principal orientation of the object.
  * 
  * @param img Image to draw on (CV_8UC3)
  * @param centroid Region centroid
  * @param angle Orientation angle in radians
  * @param length Length of the axis line to draw
  * @param color Line color (default magenta)
  * @param thickness Line thickness (default 2)
  * @return 0 on success
  */
 int drawOrientationAxis(cv::Mat &img, cv::Point centroid, double angle,
                         int length, cv::Scalar color = cv::Scalar(255, 0, 255),
                         int thickness = 2);
 
 /**
  * Draws the oriented bounding box on image.
  * Visualizes the minimum-area bounding box aligned with object.
  * 
  * @param img Image to draw on (CV_8UC3)
  * @param obb Oriented bounding box
  * @param color Line color (default cyan)
  * @param thickness Line thickness (default 2)
  * @return 0 on success
  */
 int drawOrientedBoundingBox(cv::Mat &img, cv::RotatedRect &obb,
                              cv::Scalar color = cv::Scalar(0, 255, 255),
                              int thickness = 2);
 
 /**
  * Draws feature values as text overlay on image.
  * Displays key features for debugging and visualization.
  * 
  * @param img Image to draw on (CV_8UC3)
  * @param features Feature vector to display
  * @param position Top-left position for text
  * @return 0 on success
  */
 int drawFeatureText(cv::Mat &img, FeatureVector &features, cv::Point position);
 
 /**
  * Prints feature vector to console.
  * Formatted output of all 7 features for debugging.
  * 
  * @param features Feature vector to print
  * @param label Optional label/name for the object
  * @return 0 on success
  */
 int printFeatureVector(const FeatureVector &features, std::string label = "");
 
 #endif