import unittest
import numpy as np
import cv2
from src.analytics.team_assignment import TeamAssigner
from src.core.types import Track, Detection

class TestTeamAssigner(unittest.TestCase):
    def setUp(self):
        self.assigner = TeamAssigner()

    def test_crop_torso(self):
        # Create a dummy frame 100x100
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        bbox = (20, 20, 80, 80) # 60x60 box
        
        crop = self.assigner.crop_torso(frame, bbox)
        self.assertIsNotNone(crop)
        # Expected crop logic: 
        # cx1 = 20 + 60*0.2 = 32
        # cx2 = 20 + 60*0.8 = 68
        # cy1 = 20 + 60*0.2 = 32
        # cy2 = 20 + 60*0.65 = 59
        # Width = 36, Height = 27
        # Central 50%:
        # sx1 = 32 + 36*0.25 = 41
        # sx2 = 68 - 36*0.25 = 59
        # sy1 = 32 + 27*0.25 = 38
        # sy2 = 59 - 27*0.25 = 52
        # Expected shape roughly (14, 18, 3)
        self.assertTrue(crop.shape[0] > 0)
        self.assertTrue(crop.shape[1] > 0)

    def test_get_clustering_features(self):
        # Create a pure red frame
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[:] = (0, 0, 255) # Red in BGR
        bbox = (10, 10, 90, 90)
        
        feat = self.assigner.get_clustering_features(frame, bbox)
        self.assertIsNotNone(feat)
        self.assertEqual(feat.shape, (2,)) # [a, b]

    def test_fit_and_predict(self):
        # Mock tracks and frames for two teams
        # Team A: Red jersey
        # Team B: Blue jersey
        
        frame_red = np.zeros((100, 100, 3), dtype=np.uint8)
        frame_red[:] = (0, 0, 255) # Red
        
        frame_blue = np.zeros((100, 100, 3), dtype=np.uint8)
        frame_blue[:] = (255, 0, 0) # Blue
        
        det1 = Detection(bbox=(10, 10, 90, 90), conf=0.9, cls_name="Player", cls_id=0)
        det2 = Detection(bbox=(10, 10, 90, 90), conf=0.9, cls_name="Player", cls_id=0)
        track_red = Track(track_id=1, detection=det1)
        track_blue = Track(track_id=2, detection=det2)
        
        # Fit with multiple samples to satisfy min requirement
        for _ in range(10):
            self.assigner.fit([track_red], frame_red)
            self.assigner.fit([track_blue], frame_blue)
        
        self.assigner.train_model()
        
        self.assertIsNotNone(self.assigner.team_centroids)
        
        # Predict
        self.assigner.predict(frame_red, [track_red])
        self.assigner.predict(frame_blue, [track_blue])
        
        self.assertIsNotNone(track_red.team_id)
        self.assertIsNotNone(track_blue.team_id)
        self.assertNotEqual(track_red.team_id, track_blue.team_id)

if __name__ == '__main__':
    unittest.main()
