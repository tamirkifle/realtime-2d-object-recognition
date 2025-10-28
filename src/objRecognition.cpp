/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 * 
 * Purpose: Real-time 2D object recognition system.
 * Captures video, applies thresholding, morphological filtering,
 * segmentation, feature extraction, and classification.
 * 
 * Controls:
 *   'q' - Quit
 *   't' - Toggle threshold view
 *   'm' - Toggle morphology (cleaned) view
 *   's' - Save current frame
 *   'a' - Toggle saturation enhancement
 *   '+/-' - Adjust manual threshold
 *   'd' - Toggle dynamic threshold
 *   '[/]' - Adjust morphology closing size
 *   '{/}' - Adjust morphology opening size
 *   'n' - Training mode (collect features)
 */

 #include <opencv2/opencv.hpp>
 #include <iostream>
 #include <string>
 #include <ctime>
 #include <iomanip>
 #include <sstream>
 #include "threshold.h"
 #include "morphology.h"
 
 std::string getTimestamp() {
   auto now = std::time(nullptr);
   auto tm = *std::localtime(&now);
   std::ostringstream oss;
   oss << std::put_time(&tm, "%Y%m%d_%H%M%S");
   return oss.str();
 }
 
 int main(int argc, char *argv[]) {
   cv::VideoCapture *capdev;
   int camera_id = 3;
 
   capdev = new cv::VideoCapture(camera_id);
   if (!capdev->isOpened()) {
     std::cerr << "Unable to open video device" << std::endl;
     return -1;
   }
 
   cv::Size refS((int)capdev->get(cv::CAP_PROP_FRAME_WIDTH),
                 (int)capdev->get(cv::CAP_PROP_FRAME_HEIGHT));
   std::cout << "Video size: " << refS.width << " x " << refS.height << std::endl;
 
   cv::namedWindow("Original", cv::WINDOW_AUTOSIZE);
   cv::namedWindow("Thresholded", cv::WINDOW_AUTOSIZE);
   cv::namedWindow("Cleaned", cv::WINDOW_AUTOSIZE);
 
   cv::Mat frame;
   bool show_threshold = true;
   bool show_cleaned = true;
   bool use_saturation = false;
   bool use_dynamic = true;
   int manual_threshold = 128;
   int morph_close_size = 5;
   int morph_open_size = 3;
 
   std::cout << "Object Recognition System Started" << std::endl;
   std::cout << "Controls:" << std::endl;
   std::cout << "  'q' - Quit" << std::endl;
   std::cout << "  't' - Toggle threshold view" << std::endl;
   std::cout << "  'm' - Toggle morphology (cleaned) view" << std::endl;
   std::cout << "  's' - Save frame" << std::endl;
   std::cout << "  'a' - Toggle saturation enhancement" << std::endl;
   std::cout << "  'd' - Toggle dynamic threshold" << std::endl;
   std::cout << "  '+'/'-' - Adjust manual threshold" << std::endl;
   std::cout << "  '['/']' - Adjust closing size (fill holes)" << std::endl;
   std::cout << "  '{'/'}' - Adjust opening size (remove noise)" << std::endl;
 
   while (true) {
     *capdev >> frame;
     if (frame.empty()) {
       std::cerr << "Empty frame" << std::endl;
       break;
     }
 
     cv::Mat thresholded;
     int threshold_used = use_dynamic ? -1 : manual_threshold;
     thresholdPipeline(frame, thresholded, use_saturation, threshold_used);
 
     cv::Mat cleaned;
     morphCleanup(thresholded, cleaned, morph_close_size, morph_open_size);
 
     cv::imshow("Original", frame);
     if (show_threshold) {
       cv::imshow("Thresholded", thresholded);
     }
     if (show_cleaned) {
       cv::imshow("Cleaned", cleaned);
     }
 
     char key = cv::waitKey(10);
     if (key == 'q') {
       break;
     } else if (key == 't') {
       show_threshold = !show_threshold;
       if (!show_threshold) {
         cv::destroyWindow("Thresholded");
       } else {
         cv::namedWindow("Thresholded", cv::WINDOW_AUTOSIZE);
       }
     } else if (key == 'm') {
       show_cleaned = !show_cleaned;
       if (!show_cleaned) {
         cv::destroyWindow("Cleaned");
       } else {
         cv::namedWindow("Cleaned", cv::WINDOW_AUTOSIZE);
       }
     } else if (key == 's') {
       std::string timestamp = getTimestamp();
       std::string frame_filename = "frame_" + timestamp + ".jpg";
       std::string thresh_filename = "threshold_" + timestamp + ".jpg";
       std::string cleaned_filename = "cleaned_" + timestamp + ".jpg";
       cv::imwrite(frame_filename, frame);
       cv::imwrite(thresh_filename, thresholded);
       cv::imwrite(cleaned_filename, cleaned);
       std::cout << "Saved " << frame_filename << ", " << thresh_filename 
                 << ", and " << cleaned_filename << std::endl;
     } else if (key == 'a') {
       use_saturation = !use_saturation;
       std::cout << "Saturation enhancement: " << (use_saturation ? "ON" : "OFF") << std::endl;
     } else if (key == 'd') {
       use_dynamic = !use_dynamic;
       std::cout << "Dynamic threshold: " << (use_dynamic ? "ON" : "OFF") << std::endl;
       if (!use_dynamic) {
         std::cout << "Manual threshold: " << manual_threshold << std::endl;
       }
     } else if (key == '+' || key == '=') {
       manual_threshold = std::min(255, manual_threshold + 5);
       std::cout << "Manual threshold: " << manual_threshold << std::endl;
     } else if (key == '-' || key == '_') {
       manual_threshold = std::max(0, manual_threshold - 5);
       std::cout << "Manual threshold: " << manual_threshold << std::endl;
     } else if (key == '[') {
       morph_close_size = std::max(0, morph_close_size - 1);
       std::cout << "Closing size (fill holes): " << morph_close_size << std::endl;
     } else if (key == ']') {
       morph_close_size = std::min(21, morph_close_size + 1);
       std::cout << "Closing size (fill holes): " << morph_close_size << std::endl;
     } else if (key == '{') {
       morph_open_size = std::max(0, morph_open_size - 1);
       std::cout << "Opening size (remove noise): " << morph_open_size << std::endl;
     } else if (key == '}') {
       morph_open_size = std::min(21, morph_open_size + 1);
       std::cout << "Opening size (remove noise): " << morph_open_size << std::endl;
     }
   }
 
   delete capdev;
   cv::destroyAllWindows();
   std::cout << "Terminating" << std::endl;
 
   return 0;
 }