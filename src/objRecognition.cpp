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
 *   's' - Save current frame
 *   'n' - Training mode (collect features)
 */

 #include <opencv2/opencv.hpp>
 #include <iostream>
 #include <string>
 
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
 
   cv::Mat frame;
   bool show_threshold = true;
   int save_count = 0;
 
   std::cout << "Object Recognition System Started" << std::endl;
   std::cout << "Controls: 'q'=quit, 't'=toggle threshold, 's'=save" << std::endl;
 
   while (true) {
     *capdev >> frame;
     if (frame.empty()) {
       std::cerr << "Empty frame" << std::endl;
       break;
     }
 
     cv::Mat thresholded;
     cv::cvtColor(frame, thresholded, cv::COLOR_BGR2GRAY);
     cv::threshold(thresholded, thresholded, 128, 255, cv::THRESH_BINARY_INV);
 
     cv::imshow("Original", frame);
     if (show_threshold) {
       cv::imshow("Thresholded", thresholded);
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
     } else if (key == 's') {
       std::string filename = "frame_" + std::to_string(save_count++) + ".jpg";
       cv::imwrite(filename, frame);
       std::cout << "Saved " << filename << std::endl;
     }
   }
 
   delete capdev;
   cv::destroyAllWindows();
   std::cout << "Terminating" << std::endl;
 
   return 0;
 }