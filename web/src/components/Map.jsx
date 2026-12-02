import React, { useState } from "react";
import { Map, TileLayer, Polyline } from "react-leaflet";
import "leaflet/dist/leaflet.css";
import SnakeAnim from "./SnakeAnim";

const RouteMap = ({ position, path }) => {
  const [startAnimation, setStartAnimation] = useState(false);
  const startSnake = () => setStartAnimation(!startAnimation);

  return (
    <>
      <Map style={{ height: "50vh" }} animate={true} zoom={15} bounds={path}>
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
        />
        <SnakeAnim startAnimation={startAnimation} path={path} />
        <Polyline color="#1d4ed8" positions={path} opacity={0.8} />
      </Map>
      <p></p>
      <button onClick={startSnake}>Run the route!</button>
    </>
  );
};

export default RouteMap;
