/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of feature extraction functions for
 * region-based object recognition. Computes rotation, scale, and
 * translation invariant features using central moments and shape
 * descriptors. All features remain stable under transformations.
 */

 #include "features.h"
 #include <cmath>
 #include <iostream>
 #include <iomanip>
 
 cv::Moments computeCentralMoments(cv::Mat &labels, int region_label) {
   // Create binary mask for the region
   cv::Mat region_mask = (labels == region_label);
   
   // Compute moments using OpenCV (translation invariant by definition)
   cv::Moments moments = cv::moments(region_mask, false);
   
   return moments;
 }
 
 double computeOrientationAngle(cv::Moments &moments) {
   // Extract second-order central moments
   double mu20 = moments.mu20;
   double mu02 = moments.mu02;
   double mu11 = moments.mu11;
   
   // Compute angle of axis of least central moment
   // Uses arctangent formula from moment theory
   double angle = 0.5 * atan2(2 * mu11, mu20 - mu02);
   
   return angle;
 }
 
 cv::RotatedRect computeOrientedBoundingBox(cv::Mat &labels, int region_label,
                                             const cv::Point &centroid, double angle) {
   // Collect all pixels belonging to region
   std::vector<cv::Point> region_points;
   
   for (int i = 0; i < labels.rows; i++) {
     int *label_row = labels.ptr<int>(i);
     for (int j = 0; j < labels.cols; j++) {
       if (label_row[j] == region_label) {
         region_points.push_back(cv::Point(j, i));
       }
     }
   }
   
   if (region_points.empty()) {
     return cv::RotatedRect(centroid, cv::Size2f(0, 0), 0);
   }
   
   // Rotate all points by -angle to align with axes
   double cos_angle = cos(-angle);
   double sin_angle = sin(-angle);
   
   std::vector<cv::Point2f> rotated_points;
   for (const auto &pt : region_points) {
     float dx = pt.x - centroid.x;
     float dy = pt.y - centroid.y;
     float rx = dx * cos_angle - dy * sin_angle;
     float ry = dx * sin_angle + dy * cos_angle;
     rotated_points.push_back(cv::Point2f(rx, ry));
   }
   
   // Find axis-aligned bounding box in rotated space
   float min_x = rotated_points[0].x, max_x = rotated_points[0].x;
   float min_y = rotated_points[0].y, max_y = rotated_points[0].y;
   
   for (const auto &pt : rotated_points) {
     if (pt.x < min_x) min_x = pt.x;
     if (pt.x > max_x) max_x = pt.x;
     if (pt.y < min_y) min_y = pt.y;
     if (pt.y > max_y) max_y = pt.y;
   }
   
   float width = max_x - min_x;
   float height = max_y - min_y;
   
   // Compute center of bounding box in rotated space
   float rotated_center_x = (min_x + max_x) / 2.0f;
   float rotated_center_y = (min_y + max_y) / 2.0f;
   
   // Transform center back to original coordinates
   float actual_center_x = centroid.x + rotated_center_x * cos_angle + rotated_center_y * sin_angle;
   float actual_center_y = centroid.y - rotated_center_x * sin_angle + rotated_center_y * cos_angle;
   
   // Create rotated rectangle structure
   cv::RotatedRect obb;
   obb.center = cv::Point2f(actual_center_x, actual_center_y);
   obb.size = cv::Size2f(width, height);
   obb.angle = angle * 180.0 / M_PI;
   
   return obb;
 }
 
 double computePercentFilled(int region_area, const cv::RotatedRect &obb) {
   float obb_area = obb.size.width * obb.size.height;
   
   if (obb_area == 0) return 0.0;
   
   // Compute ratio of object area to bounding box area
   return static_cast<double>(region_area) / obb_area;
 }
 
 double computeAspectRatio(cv::RotatedRect &obb) {
   float width = obb.size.width;
   float height = obb.size.height;
   
   if (width == 0 || height == 0) return 1.0;
   
   // Normalize so ratio is always >= 1.0
   if (height > width) {
     return height / width;
   } else {
     return width / height;
   }
 }
 
 int computeHuMoments(cv::Moments &moments, double hu_moments[7]) {
   // Compute 7 Hu moment invariants (rotation, scale, translation invariant)
   cv::HuMoments(moments, hu_moments);
   
   return 0;
 }
 
 double computeCompactness(cv::Mat &labels, int region_label, int area) {
   // Create binary mask for the region
   cv::Mat region_mask = (labels == region_label);
   
   // Find contours to compute perimeter
   std::vector<std::vector<cv::Point>> contours;
   cv::findContours(region_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
   
   if (contours.empty() || area == 0) return 0.0;
   
   double perimeter = cv::arcLength(contours[0], true);
   
   // Compactness = perimeter^2 / (4π * area)
   // Circle has compactness of 1.0
   double compactness = (perimeter * perimeter) / (4 * CV_PI * area);
   
   return compactness;
 }
 
 double computeExtent(cv::Mat &labels, int region_label, int region_area) {
   // Create binary mask for the region
   cv::Mat region_mask = (labels == region_label);
   
   // Find contours
   std::vector<std::vector<cv::Point>> contours;
   cv::findContours(region_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
   
   if (contours.empty() || region_area == 0) return 0.0;
   
   // Compute convex hull
   std::vector<cv::Point> hull;
   cv::convexHull(contours[0], hull);
   double hull_area = cv::contourArea(hull);
   
   if (hull_area == 0) return 0.0;
   
   // Extent = object area / convex hull area
   // Measures how convex the shape is (1.0 = perfectly convex)
   return region_area / hull_area;
 }
 
 int extractFeatures(cv::Mat &labels, int region_label, const cv::Rect &bbox,
                     const cv::Point &centroid, int area, FeatureVector &features) {
   // Compute central moments
   cv::Moments moments = computeCentralMoments(labels, region_label);
   
   // Compute orientation and oriented bounding box
   double angle = computeOrientationAngle(moments);
   cv::RotatedRect obb = computeOrientedBoundingBox(labels, region_label, centroid, angle);
   
   // Extract shape features
   features.percent_filled = computePercentFilled(area, obb);
   features.aspect_ratio = computeAspectRatio(obb);
   
   // Compute Hu moments (rotation, scale, translation invariant)
   double hu_moments[7];
   computeHuMoments(moments, hu_moments);
   features.hu_moment_1 = hu_moments[0];
   features.hu_moment_2 = hu_moments[1];
   features.hu_moment_3 = hu_moments[2];
   
   // Compute additional shape descriptors
   features.compactness = computeCompactness(labels, region_label, area);
   features.extent = computeExtent(labels, region_label, area);
   
   return 0;
 }
 
 int drawOrientationAxis(cv::Mat &img, cv::Point centroid, double angle,
                         int length, cv::Scalar color, int thickness) {
   // Compute axis endpoints from angle
   int dx = static_cast<int>(length * cos(angle));
   int dy = static_cast<int>(length * sin(angle));
   
   cv::Point end1(centroid.x - dx, centroid.y - dy);
   cv::Point end2(centroid.x + dx, centroid.y + dy);
   
   // Draw axis line through centroid
   cv::line(img, end1, end2, color, thickness);
   
   // Draw centroid marker
   cv::circle(img, centroid, 4, cv::Scalar(255, 255, 255), -1);
   cv::circle(img, centroid, 5, color, 1);
   
   return 0;
 }
 
 int drawOrientedBoundingBox(cv::Mat &img, cv::RotatedRect &obb,
                              cv::Scalar color, int thickness) {
   // Get four corner points of rotated rectangle
   cv::Point2f vertices[4];
   obb.points(vertices);
   
   // Draw four edges of bounding box
   for (int i = 0; i < 4; i++) {
     cv::line(img, vertices[i], vertices[(i + 1) % 4], color, thickness);
   }
   
   return 0;
 }
 
 int drawFeatureText(cv::Mat &img, FeatureVector &features, cv::Point position) {
   int font = cv::FONT_HERSHEY_SIMPLEX;
   double font_scale = 0.4;
   int thickness = 1;
   cv::Scalar color(255, 255, 0);
   int line_height = 15;
   
   // Prepare text lines with key features
   std::vector<std::string> text_lines;
   text_lines.push_back("PctFill: " + std::to_string(features.percent_filled).substr(0, 5));
   text_lines.push_back("Aspect: " + std::to_string(features.aspect_ratio).substr(0, 5));
   text_lines.push_back("Compact: " + std::to_string(features.compactness).substr(0, 5));
   
   // Draw each line with shadow for readability
   for (size_t i = 0; i < text_lines.size(); i++) {
     cv::Point text_pos(position.x, position.y + i * line_height);
     
     // Draw shadow
     cv::putText(img, text_lines[i], text_pos, font, font_scale, 
                 cv::Scalar(0, 0, 0), thickness + 1);
     
     // Draw text
     cv::putText(img, text_lines[i], text_pos, font, font_scale, 
                 color, thickness);
   }
   
   return 0;
 }
 
 int printFeatureVector(const FeatureVector &features, std::string label) {
   if (!label.empty()) {
     std::cout << "Feature Vector for: " << label << std::endl;
   } else {
     std::cout << "Feature Vector:" << std::endl;
   }
   
   std::cout << std::fixed << std::setprecision(4);
   std::cout << "  Percent Filled:  " << features.percent_filled << std::endl;
   std::cout << "  Aspect Ratio:    " << features.aspect_ratio << std::endl;
   std::cout << "  Hu Moment 1:     " << features.hu_moment_1 << std::endl;
   std::cout << "  Hu Moment 2:     " << features.hu_moment_2 << std::endl;
   std::cout << "  Hu Moment 3:     " << features.hu_moment_3 << std::endl;
   std::cout << "  Compactness:     " << features.compactness << std::endl;
   std::cout << "  Extent:          " << features.extent << std::endl;
   std::cout << std::endl;
   
   return 0;
 }